import re

# Dangerous HTML tags
DANGEROUS_TAGS_PATTERN = re.compile(
    r"<\s*(script|iframe|object|embed|applet|meta|form|input|button|svg|base)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)

SELF_CLOSING_DANGEROUS_TAGS = re.compile(
    r"<\s*/?\s*(script|iframe|object|embed|applet|meta|form|input|button|svg|base)\b[^>]*>",
    re.IGNORECASE,
)

# Inline events inside HTML tags (including slash-separated like <div/onclick=...> or <svg/onload=...>)
HTML_TAG_PATTERN = re.compile(r"<[a-zA-Z][^>]*>", re.DOTALL)
EVENT_HANDLERS_IN_TAG_PATTERN = re.compile(
    r"""(?:[\s/]+|(?<=<)\w+\s+)on[a-zA-Z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE,
)
STANDALONE_TAG_EVENT_PATTERN = re.compile(
    r"""(<\w+[^>]*?)[\s/]+\bon[a-zA-Z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE,
)

# Dangerous URI schemes (javascript:, vbscript:, data:text/html) in HTML attributes and Markdown links
DANGEROUS_URI_HTML = re.compile(
    r"""(href|src|action|formaction|xlink:href)\s*=\s*(?:"\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)[^"]*"|'\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)[^']*'|\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)[^\s>]+)""",
    re.IGNORECASE,
)
DANGEROUS_URI_MD = re.compile(
    r"""\[([^\]]+)\]\(\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)[^)]*\)""",
    re.IGNORECASE,
)

# External image tags in HTML <img src="...">
IMG_TAG_PATTERN = re.compile(
    r"<\s*img\b[^>]*>",
    re.IGNORECASE,
)

# Markdown external images ![alt](http...)
MD_EXTERNAL_IMAGE = re.compile(
    r"!\[([^\]]*)\]\((https?://[^)]+)\)",
    re.IGNORECASE,
)

# CSS expressions inside style attributes
CSS_EXPRESSION_PATTERN = re.compile(
    r"""style\s*=\s*["'][^"']*expression\s*\([^"']*["']""",
    re.IGNORECASE,
)


def _strip_event_handlers_from_tag(match: re.Match) -> str:
    """Elimina cualquier atributo on*= dentro de una etiqueta HTML, incluso separado por barra."""
    tag = match.group(0)
    while True:
        updated = re.sub(
            r"""([\s/]+)\bon[a-zA-Z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
            lambda m: " " if m.group(1).isspace() else "",
            tag,
            flags=re.IGNORECASE,
        )
        if updated == tag:
            break
        tag = updated
    return tag


def sanitize_llm_markdown(content: str) -> str:
    """
    Sanitizes LLM-generated markdown to neutralize prompt-injection XSS payloads
    and dangerous HTML constructs.
    """
    if not content:
        return ""

    # 0. Desenvolver representaciones textuales de lista python si vienen como string '[{\'type\': \'text\'...'
    s = content.strip()
    if (s.startswith("[{'type':") or s.startswith('[{"type":')) and ("'text':" in s or '"text":' in s):
        try:
            import ast
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                parts = [p.get("text", "") for p in parsed if isinstance(p, dict) and "text" in p]
                if parts:
                    content = "".join(parts)
        except Exception:
            pass

    sanitized = content

    # 1. Remove dangerous paired and self-closing/closing tags (<script>, <iframe>, <svg>, etc.)
    sanitized = DANGEROUS_TAGS_PATTERN.sub("", sanitized)
    sanitized = SELF_CLOSING_DANGEROUS_TAGS.sub("", sanitized)

    # 2. Remove inline event handlers (including slash-separated like <div/onclick=alert(1)>)
    sanitized = HTML_TAG_PATTERN.sub(_strip_event_handlers_from_tag, sanitized)
    sanitized = STANDALONE_TAG_EVENT_PATTERN.sub(r"\1", sanitized)

    # 3. Neutralize CSS expressions
    sanitized = CSS_EXPRESSION_PATTERN.sub("", sanitized)

    # 4. Neutralize dangerous URI schemes (javascript:, vbscript:, data:text/html)
    sanitized = DANGEROUS_URI_HTML.sub(r'\1="#"', sanitized)
    sanitized = DANGEROUS_URI_MD.sub(r"[\1](#)", sanitized)

    # 5. Remove raw HTML <img> tags
    sanitized = IMG_TAG_PATTERN.sub("", sanitized)

    # 6. Neutralize external images in markdown
    sanitized = MD_EXTERNAL_IMAGE.sub(r"[Imagen Externa Omitida: \1]", sanitized)

    return sanitized
