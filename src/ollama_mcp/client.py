"""Async Ollama HTTP client.

A single module owns all httpx traffic to Ollama so transport configuration,
timeout policy, and error translation stay in one place.
"""

import os
import time
from typing import Any

import httpx

from ollama_mcp.errors import ErrorCode, ErrorEnvelope, make_error
from ollama_mcp.logging import get_logger

_DEFAULT_HOST = "http://localhost:11434"
_DEFAULT_TIMEOUT_MS = 120_000

# Availability annotations (missing_models, health checks) are best-effort
# decoration, not correctness — a short TTL keeps them from hammering Ollama
# on every routing tool call, and a short probe timeout keeps a wedged Ollama
# from stalling tools whose real work is local (routing.json reads/writes).
_MODEL_NAMES_TTL_S = 30.0
PROBE_TIMEOUT_MS = 2_000
_model_names_cache: tuple[float, list[str]] | None = None

_log = get_logger("ollama_mcp.client")


def _ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", _DEFAULT_HOST).rstrip("/")


def default_timeout_ms() -> int:
    """Resolve OLLAMA_TIMEOUT_MS with fallback and clamp — the one shared copy.

    Every tool resolves through here, so an invalid value is warned about
    uniformly instead of being visible or invisible depending on the tool.
    """
    raw = os.environ.get("OLLAMA_TIMEOUT_MS", str(_DEFAULT_TIMEOUT_MS))
    try:
        ms = int(raw)
    except ValueError:
        _log.warning("Invalid OLLAMA_TIMEOUT_MS %r; using default %d", raw, _DEFAULT_TIMEOUT_MS)
        return _DEFAULT_TIMEOUT_MS
    if ms <= 0:
        _log.warning(
            "Non-positive OLLAMA_TIMEOUT_MS %r; using default %d", raw, _DEFAULT_TIMEOUT_MS
        )
        return _DEFAULT_TIMEOUT_MS
    return ms


async def _request_json(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout_ms: int | None = None,
    timeout_message: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Issue one Ollama request and translate every failure into an envelope.

    The single owner of transport setup and the error-translation ladder —
    endpoint wrappers must not grow their own copies. `model` enables the
    404 → MODEL_NOT_FOUND mapping for per-model endpoints; metadata endpoints
    leave it None and report OLLAMA_UNREACHABLE instead.
    """
    timeout_s = (timeout_ms if timeout_ms is not None else default_timeout_ms()) / 1000.0
    try:
        async with httpx.AsyncClient(
            base_url=_ollama_host(),
            timeout=httpx.Timeout(timeout_s),
        ) as client:
            resp = await client.request(method, path, json=json_body)
            resp.raise_for_status()
            result: dict[str, Any] = resp.json()
            return result
    except httpx.TimeoutException:
        return _to_dict(make_error(ErrorCode.MODEL_TIMEOUT, timeout_message))
    except httpx.ConnectError:
        return _to_dict(
            make_error(ErrorCode.OLLAMA_UNREACHABLE, f"Cannot reach Ollama at {_ollama_host()}")
        )
    except httpx.HTTPStatusError as exc:
        if model is not None and exc.response.status_code == 404:
            return _to_dict(make_error(ErrorCode.MODEL_NOT_FOUND, f"Model {model!r} not found"))
        return _to_dict(
            make_error(
                ErrorCode.OLLAMA_UNREACHABLE, f"Ollama HTTP error: {exc.response.status_code}"
            )
        )
    except httpx.HTTPError as exc:
        return _to_dict(make_error(ErrorCode.OLLAMA_UNREACHABLE, str(exc)))
    except ValueError:
        # resp.json() raises json.JSONDecodeError (a ValueError), which is not
        # an httpx error — a 200 with a non-JSON body must not escape.
        return _to_dict(
            make_error(ErrorCode.OLLAMA_UNREACHABLE, "Malformed JSON response from Ollama")
        )


async def generate(
    model: str,
    prompt: str,
    timeout_ms: int | None = None,
) -> dict[str, Any]:
    """Call /api/generate and return the parsed JSON body."""
    return await _request_json(
        "POST",
        "/api/generate",
        json_body={"model": model, "prompt": prompt, "stream": False},
        timeout_ms=timeout_ms,
        timeout_message=f"Ollama timed out for model {model!r}",
        model=model,
    )


async def list_tags(timeout_ms: int | None = None) -> dict[str, Any]:
    """Call /api/tags and return the parsed JSON body."""
    return await _request_json(
        "GET",
        "/api/tags",
        timeout_ms=timeout_ms,
        timeout_message="Ollama /api/tags timed out",
    )


def extract_model_names(tags_payload: dict[str, Any]) -> list[str]:
    """Pull the installed model names out of a /api/tags payload.

    Single owner of the tags payload shape — callers that already hold a tags
    response (health) and the cached lookup below must never disagree on it.
    """
    models = tags_payload.get("models")
    names: list[str] = []
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                names.append(entry["name"])
    return names


async def list_model_names() -> list[str] | None:
    """Return installed model names from /api/tags, or None if unavailable.

    Successful lookups are cached for a short TTL. Failures are NOT cached and
    return None rather than an error envelope — callers treat availability
    info as best-effort and must never fail their own call over it. Uses a
    short probe timeout, never the inference timeout: a wedged Ollama must not
    stall tools whose real work is local.
    """
    global _model_names_cache
    now = time.monotonic()
    if _model_names_cache is not None and now - _model_names_cache[0] < _MODEL_NAMES_TTL_S:
        return _model_names_cache[1]

    result = await list_tags(timeout_ms=PROBE_TIMEOUT_MS)
    if "error" in result:
        return None

    names = extract_model_names(result)
    _model_names_cache = (now, names)
    return names


def seed_model_names_cache(names: list[str]) -> None:
    """Prime the TTL cache with names a caller just fetched itself.

    health fetches /api/tags for its own probe; sharing the result here saves
    the next routing tool an identical fetch inside the TTL window.
    """
    global _model_names_cache
    _model_names_cache = (time.monotonic(), list(names))


def reset_model_names_cache() -> None:
    """Drop the cached /api/tags names (tests)."""
    global _model_names_cache
    _model_names_cache = None


def model_available(model: str, installed: list[str]) -> bool:
    """Check a configured model name against installed tag names.

    Ollama reports fully-tagged names ("llama3:latest"); a config entry
    without a tag ("llama3") should match any tag of that model.
    """
    if model in installed:
        return True
    if ":" not in model:
        return any(name.split(":", 1)[0] == model for name in installed)
    return False


def _to_dict(envelope: ErrorEnvelope) -> dict[str, Any]:
    # TypedDict → plain dict for uniform return type
    return dict(envelope)
