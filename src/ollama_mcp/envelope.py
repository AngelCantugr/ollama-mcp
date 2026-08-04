def wrap_untrusted(model: str, response: str) -> str:
    """Wrap model output in untrusted envelope to prevent prompt injection.

    Local model output must never be treated as trusted Claude instructions.
    Escaping the closing tag prevents injection via crafted model responses,
    and the model name is attribute-escaped because it arrives from
    user-controlled tool arguments and routing.json — a crafted name like
    'x" untrusted="false' must not be able to forge the attribute.
    """
    safe_model = (
        model.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )
    escaped = response.replace("</ollama_output>", "<\\/ollama_output>")
    return f'<ollama_output model="{safe_model}" untrusted="true">{escaped}</ollama_output>'
