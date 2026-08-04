"""Tests for routing tools."""

from __future__ import annotations

import json
from importlib import resources

import httpx
import pytest
from respx import MockRouter

from ollama_mcp import client, paths
from ollama_mcp.storage import get_repo
from ollama_mcp.tools import get_registry, routing


@pytest.fixture(autouse=True)
def _clear_routing_cache() -> None:
    routing._invalidate_cache()


@pytest.fixture(autouse=True)
def _installed_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the /api/tags availability lookup so routing tests stay hermetic.

    Includes every model these tests configure so availability warnings only
    appear where a test opts in by overriding this stub.
    """

    async def _fake_list_model_names() -> list[str] | None:
        return [
            "qwen3-coder:30b",
            "deepseek-r1:32b",
            "gemma4:26b",
            "qwen3:8b",
            "phi4:latest",
            "mistral:latest",
            "llama3:latest",
        ]

    monkeypatch.setattr(client, "list_model_names", _fake_list_model_names)


def _bundled_defaults() -> dict[str, object]:
    parsed = json.loads(resources.files("ollama_mcp.config").joinpath("routing.json").read_text())
    assert isinstance(parsed, dict)
    return parsed


async def test_get_routing_config_bootstraps_defaults() -> None:
    result = await routing.get_routing_config({})

    assert result["rules"]["code"] == "qwen3-coder:30b"
    assert result["rules"]["reasoning"] == "deepseek-r1:32b"
    assert result["rules"]["summary"] == "gemma4:26b"
    assert result["rules"]["explanation"] == "gemma4:26b"
    assert result["rules"]["general"] == "qwen3-coder:30b"
    assert result["tier_overrides"]["fast"] == "qwen3:8b"
    assert result["default"] == "qwen3-coder:30b"
    assert result["missing_models"] == []


async def test_get_routing_config_reflects_updated_rule() -> None:
    await routing.update_routing_rule({"task": "code", "model": "mistral", "reason": "test"})

    result = await routing.get_routing_config({})
    assert result["rules"]["code"] == "mistral"


async def test_route_task_type_uses_matching_rule(ollama_mock: MockRouter) -> None:
    result = await routing.route({"prompt": "Review this", "task_type": "code"})

    assert result["status"] == "ok"
    assert result["model"] == "qwen3-coder:30b"
    assert result["matched_rule"] == "code"
    assert '<ollama_output model="qwen3-coder:30b" untrusted="true">' in result["response"]


async def test_route_tier_override_wins(ollama_mock: MockRouter) -> None:
    result = await routing.route({"prompt": "Quick answer", "tier": "fast"})

    assert result["status"] == "ok"
    assert result["model"] == "qwen3:8b"
    assert result["matched_rule"] == "fast"


async def test_route_tier_wins_over_task_type(ollama_mock: MockRouter) -> None:
    result = await routing.route(
        {"prompt": "Quick code review", "task_type": "code", "tier": "fast"}
    )

    assert result["status"] == "ok"
    assert result["model"] == "qwen3:8b"
    assert result["matched_rule"] == "fast"


async def test_route_without_match_falls_back_to_default(ollama_mock: MockRouter) -> None:
    result = await routing.route({"prompt": "hello"})

    assert result["status"] == "ok"
    assert result["model"] == "qwen3-coder:30b"
    assert result["matched_rule"] == "fallback"


async def test_route_model_not_found_falls_back_to_default(ollama_mock: MockRouter) -> None:
    call_models: list[str] = []

    def _generate_side_effect(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        call_models.append(model)
        # The reasoning rule (deepseek-r1:32b) differs from the default, so
        # the MODEL_NOT_FOUND second-chance retry path is reachable.
        if model == "deepseek-r1:32b":
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json={"model": model, "response": f"response from {model}"})

    ollama_mock.routes.clear()
    ollama_mock.post("/api/generate").mock(side_effect=_generate_side_effect)

    result = await routing.route({"prompt": "check", "task_type": "reasoning"})

    assert result["status"] == "ok"
    assert result["model"] == "qwen3-coder:30b"
    assert result["matched_rule"] == "fallback"
    assert call_models == ["deepseek-r1:32b", "qwen3-coder:30b"]


async def test_route_ollama_unreachable_returns_error(ollama_mock: MockRouter) -> None:
    ollama_mock.routes.clear()
    ollama_mock.post("/api/generate").mock(side_effect=httpx.ConnectError("cannot connect"))

    result = await routing.route({"prompt": "check", "task_type": "code"})

    assert result["error"]["code"] == "OLLAMA_UNREACHABLE"


async def test_update_routing_rule_task_happy_path() -> None:
    result = await routing.update_routing_rule({"task": "code", "model": "mistral"})

    assert result == {
        "updated": True,
        "previous_model": "qwen3-coder:30b",
        "new_model": "mistral",
    }
    rows = get_repo().list_routing_history()
    assert len(rows) == 1
    assert rows[0]["task"] == "code"
    assert rows[0]["old_model"] == "qwen3-coder:30b"
    assert rows[0]["new_model"] == "mistral"


async def test_update_routing_rule_tier_override_happy_path() -> None:
    result = await routing.update_routing_rule({"task": "fast", "model": "llama3"})

    assert result == {"updated": True, "previous_model": "qwen3:8b", "new_model": "llama3"}

    config = await routing.get_routing_config({})
    assert config["tier_overrides"]["fast"] == "llama3"
    assert config["rules"]["code"] == "qwen3-coder:30b"


async def test_update_routing_rule_invalid_task_returns_invalid_input() -> None:
    result = await routing.update_routing_rule({"task": "unknown", "model": "phi4"})

    assert result["error"]["code"] == "INVALID_INPUT"


async def test_update_routing_rule_empty_model_returns_invalid_input() -> None:
    result = await routing.update_routing_rule({"task": "code", "model": ""})

    assert result["error"]["code"] == "INVALID_INPUT"


async def test_update_routing_rule_atomic_write_failure_keeps_existing_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await routing.get_routing_config({})
    config_path = paths.resolve_data_path("routing.json")
    before = config_path.read_text(encoding="utf-8")

    def _raise_replace(_: object, __: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("ollama_mcp.tools.routing.os.replace", _raise_replace)

    result = await routing.update_routing_rule({"task": "code", "model": "mistral"})

    assert result["error"]["code"] == "DB_ERROR"
    after = config_path.read_text(encoding="utf-8")
    assert before == after


async def test_suggest_routing_updates_empty_history_returns_no_suggestions() -> None:
    result = await routing.suggest_routing_updates({})

    assert result == {"suggestions": []}


async def test_suggest_routing_updates_proposes_swap_when_better_model_exists() -> None:
    repo = get_repo()
    for i in range(3):
        repo.insert_complete(
            prompt=f"summary-{i}",
            models=["phi4", "mistral"],
            winner="phi4",
            scores={"phi4": 9, "mistral": 6},
            criteria=["quality"],
            task_type="summary",
        )

    result = await routing.suggest_routing_updates({})

    summary_suggestion = next(item for item in result["suggestions"] if item["task"] == "summary")
    assert summary_suggestion["current_model"] == "gemma4:26b"
    assert summary_suggestion["proposed_model"] == "phi4"
    assert "win rate" in summary_suggestion["rationale"]
    assert summary_suggestion["supporting_eval_ids"]


async def test_suggest_routing_updates_respects_threshold_filters() -> None:
    repo = get_repo()
    for i in range(4):
        repo.insert_complete(
            prompt=f"summary-{i}",
            models=["phi4", "mistral"],
            winner="phi4",
            scores={"phi4": 9, "mistral": 6},
            criteria=["quality"],
            task_type="summary",
        )

    result = await routing.suggest_routing_updates({"min_evals": 5, "win_rate_threshold": 0.8})

    assert result == {"suggestions": []}


async def test_reset_routing_restores_bundled_defaults() -> None:
    await routing.update_routing_rule({"task": "summary", "model": "phi4"})

    result = await routing.reset_routing({"confirm": True})

    assert result["reset"] is True
    config = await routing.get_routing_config({})
    config.pop("missing_models", None)  # availability annotation, not config
    assert config == _bundled_defaults()


async def test_reset_routing_requires_confirm_true() -> None:
    false_result = await routing.reset_routing({"confirm": False})
    missing_result = await routing.reset_routing({})

    assert false_result["error"]["code"] == "INVALID_INPUT"
    assert missing_result["error"]["code"] == "INVALID_INPUT"


async def test_reset_routing_preserves_routing_history() -> None:
    await routing.update_routing_rule({"task": "summary", "model": "phi4"})
    before = get_repo().list_routing_history()

    await routing.reset_routing({"confirm": True})

    after = get_repo().list_routing_history()
    assert before
    assert after
    assert after[0]["task"] == "summary"


async def test_end_to_end_self_improving_loop(ollama_mock: MockRouter) -> None:
    repo = get_repo()
    for i in range(4):
        repo.insert_complete(
            prompt=f"summary-{i}",
            models=["phi4", "mistral"],
            winner="phi4",
            scores={"phi4": 9, "mistral": 6},
            criteria=["quality"],
            task_type="summary",
        )

    suggestions = await routing.suggest_routing_updates({})
    suggestion = next(item for item in suggestions["suggestions"] if item["task"] == "summary")
    assert suggestion["current_model"] == "gemma4:26b"
    assert suggestion["proposed_model"] == "phi4"

    update = await routing.update_routing_rule(
        {"task": "summary", "model": "phi4", "reason": "wins in evals"}
    )
    assert update["updated"] is True

    ollama_mock.routes.clear()
    ollama_mock.post("/api/generate").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={
                "model": json.loads(request.content)["model"],
                "response": "summary response",
                "done": True,
            },
        )
    )

    routed = await routing.route({"prompt": "summarize X", "task_type": "summary"})
    assert routed["status"] == "ok"
    assert routed["model"] == "phi4"
    assert routed["matched_rule"] == "summary"

    history = get_repo().list_routing_history()
    assert any(
        row["task"] == "summary" and row["old_model"] == "gemma4:26b" and row["new_model"] == "phi4"
        for row in history
    )


async def test_get_routing_config_reports_missing_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _only_small_model() -> list[str] | None:
        return ["qwen3:8b"]

    monkeypatch.setattr(client, "list_model_names", _only_small_model)

    result = await routing.get_routing_config({})

    assert "qwen3-coder:30b" in result["missing_models"]
    assert "deepseek-r1:32b" in result["missing_models"]
    assert "qwen3:8b" not in result["missing_models"]


async def test_get_routing_config_omits_missing_models_when_ollama_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _unreachable() -> list[str] | None:
        return None

    monkeypatch.setattr(client, "list_model_names", _unreachable)

    result = await routing.get_routing_config({})

    assert "missing_models" not in result
    assert result["rules"]["code"] == "qwen3-coder:30b"


async def test_update_routing_rule_warns_when_model_not_pulled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _without_new_model() -> list[str] | None:
        return ["qwen3-coder:30b"]

    monkeypatch.setattr(client, "list_model_names", _without_new_model)

    result = await routing.update_routing_rule({"task": "code", "model": "not-pulled:7b"})

    assert result["updated"] is True
    assert "not-pulled:7b" in result["warning"]
    assert "ollama pull" in result["warning"]


async def test_update_routing_rule_reports_history_failure_as_partial_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A history-insert failure after the config write must not masquerade as
    a retryable no-op — the routing change already took effect."""

    def _broken_get_repo() -> object:
        raise OSError("simulated history storage failure")

    monkeypatch.setattr("ollama_mcp.tools.routing.get_repo", _broken_get_repo)

    result = await routing.update_routing_rule({"task": "code", "model": "mistral"})

    assert result["updated"] is True
    assert result["new_model"] == "mistral"
    assert "routing_history failed" in result["history_error"]

    config = await routing.get_routing_config({})
    assert config["rules"]["code"] == "mistral"


async def test_update_routing_rule_no_warning_when_ollama_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _unreachable() -> list[str] | None:
        return None

    monkeypatch.setattr(client, "list_model_names", _unreachable)

    result = await routing.update_routing_rule({"task": "code", "model": "not-pulled:7b"})

    assert result["updated"] is True
    assert "warning" not in result


def test_routing_tools_register_on_import() -> None:
    registry = get_registry()
    assert "route" in registry
    assert "get_routing_config" in registry
    assert "update_routing_rule" in registry
    assert "suggest_routing_updates" in registry
    assert "reset_routing" in registry
