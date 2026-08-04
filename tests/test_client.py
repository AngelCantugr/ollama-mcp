"""Tests for the Ollama HTTP client helpers (availability path)."""

from __future__ import annotations

import httpx
from respx import MockRouter

from ollama_mcp import client


async def test_list_model_names_returns_installed_names(ollama_mock: MockRouter) -> None:
    names = await client.list_model_names()

    assert names == ["llama3:latest"]


async def test_list_model_names_caches_within_ttl(ollama_mock: MockRouter) -> None:
    first = await client.list_model_names()
    second = await client.list_model_names()

    assert first == second == ["llama3:latest"]
    assert ollama_mock.get("/api/tags").call_count == 1


async def test_list_model_names_returns_none_when_unreachable(ollama_mock: MockRouter) -> None:
    ollama_mock.routes.clear()
    ollama_mock.get("/api/tags").mock(side_effect=httpx.ConnectError("cannot connect"))

    assert await client.list_model_names() is None


async def test_list_model_names_returns_none_on_malformed_json(ollama_mock: MockRouter) -> None:
    """A 200 with a non-JSON body must honor the never-raise contract."""
    ollama_mock.routes.clear()
    ollama_mock.get("/api/tags").respond(200, text="<html>proxy error</html>")

    assert await client.list_model_names() is None


async def test_list_model_names_does_not_cache_failures(ollama_mock: MockRouter) -> None:
    ollama_mock.routes.clear()
    route = ollama_mock.get("/api/tags")
    route.mock(side_effect=httpx.ConnectError("down"))

    assert await client.list_model_names() is None

    route.mock(return_value=httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]}))
    assert await client.list_model_names() == ["qwen3:8b"]


def test_extract_model_names_skips_malformed_entries() -> None:
    payload = {
        "models": [
            {"name": "llama3:latest"},
            {"digest": "no-name-key"},
            "not-a-dict",
            {"name": 42},
        ]
    }

    assert client.extract_model_names(payload) == ["llama3:latest"]


def test_model_available_matches_bare_name_against_tags() -> None:
    installed = ["llama3:latest", "qwen3-coder:30b"]

    assert client.model_available("llama3", installed)
    assert client.model_available("qwen3-coder:30b", installed)
    assert not client.model_available("qwen3-coder:7b", installed)
    assert not client.model_available("mistral", installed)
