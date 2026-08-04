"""Tests for discovery tools."""

from pathlib import Path

import httpx
import pytest
from respx import MockRouter

from ollama_mcp.tools import discovery, get_registry


async def test_list_models_happy_path(ollama_mock: MockRouter) -> None:
    result = await discovery.list_models({})

    assert "models" in result
    models = result["models"]
    assert isinstance(models, list)
    assert len(models) == 1
    first = models[0]
    assert first["name"] == "llama3:latest"
    assert "digest" in first
    assert "family" in first
    assert "size" in first
    assert "modified" in first


async def test_list_models_ollama_unreachable(ollama_mock: MockRouter) -> None:
    ollama_mock.routes.clear()
    ollama_mock.get("/api/tags").mock(side_effect=httpx.ConnectError("cannot connect"))

    result = await discovery.list_models({})

    assert result["error"]["code"] == "OLLAMA_UNREACHABLE"


async def test_list_models_formats_size_as_gb(ollama_mock: MockRouter) -> None:
    ollama_mock.routes.clear()
    ollama_mock.get("/api/tags").respond(
        200,
        json={
            "models": [
                {
                    "name": "llama3",
                    "digest": "sha256:abc",
                    "details": {"family": "llama"},
                    "size": 4_700_000_000,
                    "modified_at": "2026-05-01",
                }
            ]
        },
    )

    result = await discovery.list_models({})

    assert result["models"][0]["size"] == "4.7GB"


async def test_health_happy_path(ollama_mock: MockRouter) -> None:
    result = await discovery.health({})

    assert result["ollama"] == "ok"
    assert result["db"] == "ok"
    assert Path(result["data_dir"]).exists()


async def test_health_seeds_model_names_cache(ollama_mock: MockRouter) -> None:
    """health's tags fetch should prime the TTL cache so a following routing
    call doesn't re-fetch /api/tags inside the window."""
    from ollama_mcp import client

    await discovery.health({})
    tags_calls_after_health = ollama_mock.get("/api/tags").call_count

    names = await client.list_model_names()

    assert names == ["llama3:latest"]
    assert ollama_mock.get("/api/tags").call_count == tags_calls_after_health


async def test_health_reports_routing_model_drift(ollama_mock: MockRouter) -> None:
    """Only llama3:latest is installed in the mock, so every model in the
    bundled routing defaults should be reported missing."""
    result = await discovery.health({})

    assert result["routing_models_available"] is False
    assert "qwen3-coder:30b" in result["routing_models_missing"]


async def test_health_omits_routing_drift_when_ollama_unreachable(
    ollama_mock: MockRouter,
) -> None:
    ollama_mock.routes.clear()
    ollama_mock.get("/api/tags").mock(side_effect=httpx.ConnectError("cannot connect"))

    result = await discovery.health({})

    assert "routing_models_available" not in result
    assert "routing_models_missing" not in result


async def test_health_ollama_unreachable(ollama_mock: MockRouter) -> None:
    ollama_mock.routes.clear()
    ollama_mock.get("/api/tags").mock(side_effect=httpx.ConnectError("cannot connect"))

    result = await discovery.health({})

    assert result["ollama"] == "unreachable"
    assert result["db"] == "ok"
    assert "data_dir" in result


async def test_health_db_status_unwritable_on_os_error(
    monkeypatch: pytest.MonkeyPatch, ollama_mock: MockRouter
) -> None:
    def _raise_os_error(filename: str) -> Path:
        raise OSError(f"permission denied: {filename}")

    monkeypatch.setattr("ollama_mcp.tools.discovery.paths.create_data_file", _raise_os_error)

    result = await discovery.health({})

    assert result["ollama"] == "ok"
    assert result["db"] == "unwritable"


def test_discovery_tools_register_on_import() -> None:
    # Keep a module reference so static analysis does not prune the import.
    assert discovery is not None
    registry = get_registry()
    assert "list_models" in registry
    assert "health" in registry
