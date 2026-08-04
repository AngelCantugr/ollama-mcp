import html
import re

# Matches an envelope-closing tag prefix in any case, with the tag name at a
# word boundary: '</ollama_output>', '</OLLAMA_OUTPUT>', '</ollama_output >'
# all match (whitespace before '>' is a valid XML end tag, and lenient readers
# match tags case-insensitively), while distinct legitimate tag names like
# '</ollama_outputs>' are left untouched.
_CLOSING_TAG_RE = re.compile(r"</(ollama_output)(?![\w-])", re.IGNORECASE)


def wrap_untrusted(model: str, response: str) -> str:
    """Wrap model output in untrusted envelope to prevent prompt injection.

    Local model output must never be treated as trusted Claude instructions.
    The closing-tag escape is case-insensitive and boundary-aware so no
    variant a lenient parser would accept can close the envelope early. The
    model name is attribute-escaped via the stdlib (order-safe by
    construction) because it arrives from user-controlled tool arguments and
    routing.json — a crafted name like 'x" untrusted="false' must not be able
    to forge the attribute.
    """
    safe_model = html.escape(model, quote=True)
    escaped = _CLOSING_TAG_RE.sub(r"<\\/\1", response)
    return f'<ollama_output model="{safe_model}" untrusted="true">{escaped}</ollama_output>'
