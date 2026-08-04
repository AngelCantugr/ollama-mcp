import enum
from typing import Any, TypedDict


class ErrorCode(enum.StrEnum):
    OLLAMA_UNREACHABLE = "OLLAMA_UNREACHABLE"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_TIMEOUT = "MODEL_TIMEOUT"
    INVALID_INPUT = "INVALID_INPUT"
    DB_ERROR = "DB_ERROR"


RETRYABLE: dict[ErrorCode, bool] = {
    ErrorCode.OLLAMA_UNREACHABLE: True,
    ErrorCode.MODEL_NOT_FOUND: False,
    ErrorCode.MODEL_TIMEOUT: True,
    ErrorCode.INVALID_INPUT: False,
    ErrorCode.DB_ERROR: True,  # transient lock contention is plausible
}


class ErrorDetail(TypedDict):
    code: str
    message: str
    retryable: bool


class ErrorEnvelope(TypedDict):
    error: ErrorDetail


def extract_error(payload: dict[str, Any]) -> ErrorDetail | None:
    """Return the normalized error detail from a payload, or None on success.

    The single reader for the unified envelope: a malformed error field (not a
    dict, or missing code/message) normalizes to an OLLAMA_UNREACHABLE detail
    so every tool degrades the same way instead of each hand-rolling a check.
    """
    if "error" not in payload:
        return None
    err = payload.get("error")
    if (
        isinstance(err, dict)
        and isinstance(err.get("code"), str)
        and isinstance(err.get("message"), str)
    ):
        retryable = err.get("retryable")
        return {
            "code": err["code"],
            "message": err["message"],
            "retryable": retryable if isinstance(retryable, bool) else True,
        }
    return make_error(ErrorCode.OLLAMA_UNREACHABLE, "Unexpected error format from Ollama client")[
        "error"
    ]


def status_from_code(code: str) -> str:
    """Map an envelope error code to the per-model result status vocabulary."""
    return "timeout" if code == ErrorCode.MODEL_TIMEOUT.value else "error"


def make_error(code: ErrorCode, message: str, *, retryable: bool | None = None) -> ErrorEnvelope:
    """Build the unified error envelope.

    `retryable` defaults from the RETRYABLE table; pass an explicit value only
    when a path knowingly deviates (e.g. deterministic internal bugs reported
    under DB_ERROR must not invite retries). Keeping the override here — not
    as post-hoc dict mutation at call sites — keeps the table authoritative.
    """
    resolved = RETRYABLE[code] if retryable is None else retryable
    return {"error": {"code": code.value, "message": message, "retryable": resolved}}
