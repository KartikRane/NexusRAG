"""Check conservative cleanup and semantic structure preservation."""

import pytest

from nexus_rag.ingestion.normalization import normalize_text


@pytest.mark.parametrize("text", ["", " \t\r\n\x00", "\n\n"])
def test_empty_text(text: str) -> None:
    assert normalize_text(text) == ""


def test_newlines_nulls_and_outer_blank_lines() -> None:
    assert normalize_text(" \r\n# Heading\x00\r\n\t\rNext\r\n\n") == (
        "# Heading\n\nNext"
    )


def test_code_indentation_hard_breaks_and_unicode() -> None:
    text = (
        "# Café λ\n\n```python\n    if x² > 0:\n\treturn '日本語'\n```\n\nLine  \nNext"
    )
    assert normalize_text(text) == text
    assert normalize_text(normalize_text(text)) == text


def test_first_line_indentation_is_preserved() -> None:
    assert normalize_text("\n    return 1\n") == "    return 1"
