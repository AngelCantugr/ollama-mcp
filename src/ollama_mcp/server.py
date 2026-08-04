"""MCP stdio server entry point.

Stdout is reserved for the MCP wire protocol — all logging goes to stderr.
The tool registry starts empty at Wave 1; handlers are added in later waves.
"""

import asyncio
import json

import mcp.types as types
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server

from ollama_mcp import logging as mcp_logging
from ollama_mcp.errors import ErrorCode, make_error
from ollama_mcp.storage import get_repo
from ollama_mcp.storage.db import close_cached_connection

# Importing the tools package triggers auto-discovery of every submodule
# (see ollama_mcp/tools/__init__.py). Each module's @register_tool decorator
# fires at import time, populating the registry. New tools just need to
# exist as a submodule — server.py never enumerates them.
from ollama_mcp.tools import get_registry

_log = mcp_logging.get_logger("ollama_mcp.server")

app = Server("ollama-mcp")


@app.list_tools()  # type: ignore[no-untyped-call,untyped-decorator]
async def list_tools() -> list[types.Tool]:
    registry = get_registry()
    return [
        types.Tool(name=name, description=desc, inputSchema=schema)
        for name, (desc, schema, _) in registry.items()
    ]


@app.call_tool()  # type: ignore[untyped-decorator]
async def call_tool(name: str, arguments: dict[str, object]) -> list[types.TextContent]:
    registry = get_registry()
    if name not in registry:
        # Unknown tool — same structured envelope every other error path uses.
        payload = make_error(ErrorCode.INVALID_INPUT, f"Unknown tool: {name}")
        return [types.TextContent(type="text", text=json.dumps(payload))]
    _, _, handler = registry[name]
    try:
        result = await handler(arguments)
        text = json.dumps(result)
    except Exception as exc:
        # Tool handlers translate expected failures themselves; anything that
        # reaches here is a bug, but it must still surface as an envelope
        # rather than crashing the MCP response stream. Internal bugs are
        # deterministic — override DB_ERROR's default retryable=true so the
        # client doesn't retry a permanently failing call.
        _log.error("unhandled exception in tool %s", name, exc_info=True)
        payload = make_error(
            ErrorCode.DB_ERROR, f"internal error in tool {name!r}: {exc}", retryable=False
        )
        text = json.dumps(payload)
    return [types.TextContent(type="text", text=text)]


async def _main() -> None:
    _log.info("ollama-mcp server starting")
    # Run migrations at startup so every tool sees a ready schema and we fail
    # fast before opening the MCP stdio transport if storage is unhealthy.
    # get_repo() migrates AND primes the shared connection cache — using it
    # here keeps startup and tool calls on the same connection lifecycle.
    try:
        get_repo()
    except Exception:
        _log.error("database migration failed during startup", exc_info=True)
        raise

    try:
        async with stdio_server() as (read_stream, write_stream):
            init_opts: InitializationOptions = app.create_initialization_options()
            await app.run(read_stream, write_stream, init_opts)
    finally:
        # The connection is WAL-mode; an explicit close runs the checkpoint so
        # evals.db-wal/-shm don't outlive a normal shutdown. A close failure
        # must not replace whatever exception ended app.run.
        try:
            close_cached_connection()
        except Exception:
            _log.error("failed to close cached DB connection at shutdown", exc_info=True)


def main() -> None:
    asyncio.run(_main())
