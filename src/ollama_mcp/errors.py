import enum
from typing import TypedDict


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


def make_error(code: ErrorCode, message: str, *, retryable: bool | None = None) -> ErrorEnvelope:
    """Build the unified error envelope.

    `retryable` defaults from the RETRYABLE table; pass an explicit value only
    when a path knowingly deviates (e.g. deterministic internal bugs reported
    under DB_ERROR must not invite retries). Keeping the override here — not
    as post-hoc dict mutation at call sites — keeps the table authoritative.
    """
    resolved = RETRYABLE[code] if retryable is None else retryable
    return {"error": {"code": code.value, "message": message, "retryable": resolved}}
