import html


def wrap_untrusted(model: str, response: str) -> str:
    """Wrap model output in untrusted envelope to prevent prompt injection.

    Local model output must never be treated as trusted Claude instructions.
    The closing-tag escape matches the tag-name prefix, not the exact string,
    so whitespace variants like '</ollama_output >' (valid XML end tags)
    cannot close the envelope early. The model name is attribute-escaped via
    the stdlib (order-safe by construction) because it arrives from
    user-controlled tool arguments and routing.json — a crafted name like
    'x" untrusted="false' must not be able to forge the attribute.
    """
    safe_model = html.escape(model, quote=True)
    escaped = response.replace("</ollama_output", "<\\/ollama_output")
    return f'<ollama_output model="{safe_model}" untrusted="true">{escaped}</ollama_output>'
