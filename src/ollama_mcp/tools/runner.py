"""Work mode tool handlers."""

import time
from typing import Any

from ollama_mcp import client
from ollama_mcp.envelope import wrap_untrusted
from ollama_mcp.errors import ErrorCode, extract_error, make_error
from ollama_mcp.logging import duration_ms as _duration_ms
from ollama_mcp.logging import get_logger, log_tool_call
from ollama_mcp.tools import register_tool

_log = get_logger("ollama_mcp.tools.runner")


@register_tool(
    name="run",
    description=(
        "Run a prompt through a specific local Ollama model. Returns the model's response "
        "wrapped in an untrusted-output envelope."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "model": {"type": "string", "description": "Name of a model already pulled in Ollama."},
            "prompt": {"type": "string", "description": "Prompt to send to the model."},
            "timeout_ms": {
                "type": "integer",
                "minimum": 1,
                "description": "Per-call timeout. Defaults to OLLAMA_TIMEOUT_MS env var or 120000.",
            },
        },
        "required": ["model", "prompt"],
    },
)
async def run(arguments: dict[str, Any]) -> dict[str, Any]:
    """Run a prompt against one local model and return wrapped output."""
    start = time.monotonic()

    if "model" not in arguments:
        return _invalid_input(start, "Field 'model' is required.")
    if "prompt" not in arguments:
        return _invalid_input(start, "Field 'prompt' is required.")

    model = arguments["model"]
    prompt = arguments["prompt"]
    timeout_arg = arguments.get("timeout_ms")

    if not isinstance(model, str):
        return _invalid_input(start, "Field 'model' must be a string.")
    if not isinstance(prompt, str):
        return _invalid_input(start, "Field 'prompt' must be a string.", model=model)

    timeout_ms: int
    if timeout_arg is None:
        timeout_ms = client.default_timeout_ms()
    elif isinstance(timeout_arg, int) and timeout_arg >= 1:
        timeout_ms = timeout_arg
    else:
        return _invalid_input(
            start, "Field 'timeout_ms' must be an integer >= 1 when provided.", model=model
        )

    # client.generate translates transport failures into envelopes; the
    # error branch below is the only failure path.
    result = await client.generate(model=model, prompt=prompt, timeout_ms=timeout_ms)

    duration_ms = _duration_ms(start)
    error_detail = extract_error(result)
    if error_detail is not None:
        log_tool_call(
            tool="run",
            duration_ms=duration_ms,
            model=model,
            status="error",
            error_code=error_detail["code"],
            eval_id=None,
        )
        return {"error": dict(error_detail), "duration_ms": duration_ms}

    raw_response = result.get("response")
    if not isinstance(raw_response, str):
        return _error_result(
            start, ErrorCode.OLLAMA_UNREACHABLE, "Malformed Ollama response payload", model=model
        )

    response = wrap_untrusted(model, raw_response)
    log_tool_call(
        tool="run",
        duration_ms=duration_ms,
        model=model,
        status="ok",
        error_code=None,
        eval_id=None,
    )
    return {"model": model, "response": response, "duration_ms": duration_ms, "status": "ok"}


def _invalid_input(start: float, message: str, model: str | None = None) -> dict[str, Any]:
    return _error_result(start, ErrorCode.INVALID_INPUT, message, model=model)


def _error_result(
    start: float, code: ErrorCode, message: str, model: str | None = None
) -> dict[str, Any]:
    duration_ms = _duration_ms(start)
    log_tool_call(
        tool="run",
        duration_ms=duration_ms,
        model=model,
        status="error",
        error_code=code.value,
        eval_id=None,
    )
    payload = make_error(code, message)
    return {"error": payload["error"], "duration_ms": duration_ms}
