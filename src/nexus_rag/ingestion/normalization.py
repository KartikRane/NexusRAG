"""Conservative normalization that retains Markdown and code structure."""


def normalize_text(text: str) -> str:
    """Normalize newlines/nulls and remove outer blank lines.

    Whitespace-only lines become empty lines. Indentation, internal blank lines,
    Unicode, tabs, and trailing Markdown hard-break spaces otherwise survive.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = ["" if not line.strip() else line for line in text.split("\n")]
    start, end = 0, len(lines)
    while start < end and not lines[start]:
        start += 1
    while end > start and not lines[end - 1]:
        end -= 1
    return "\n".join(lines[start:end])
