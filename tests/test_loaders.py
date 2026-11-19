"""Exercise real formats, provenance, portable IDs, and explicit failures."""

from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.errors import PdfReadError

from nexus_rag.ingestion.loaders import UnsupportedFormatError, load_document

FIXTURES = Path(__file__).parent / "fixtures" / "documents"


@pytest.mark.parametrize(
    ("relative", "file_type", "phrase"),
    [
        ("rag.md", "md", "# Retrieval-Augmented Generation"),
        ("nested/embeddings.txt", "txt", "日本語"),
    ],
)
def test_text_formats(relative: str, file_type: str, phrase: str) -> None:
    records = load_document(FIXTURES / relative, source=relative)
    assert len(records) == 1
    document = records[0]
    assert phrase in document.content
    assert document.file_type == file_type
    assert document.source == relative
    assert document.filename == Path(relative).name
    assert document.page_number is None


def test_pdf_page_provenance() -> None:
    documents = load_document(FIXTURES / "agents.pdf", source="agents.pdf")
    assert [document.page_number for document in documents] == [1, 2]
    assert "Agentic AI" in documents[0].content
    assert "Bounded correction" in documents[1].content
    assert documents[0].document_id == documents[1].document_id
    assert all(document.metadata["page_count"] == 2 for document in documents)


def test_document_ids_are_portable_and_content_sensitive(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("same", encoding="utf-8")
    second.write_text("same", encoding="utf-8")
    one = load_document(first, source="corpus/note.txt")[0]
    two = load_document(second, source="corpus/note.txt")[0]
    assert one.document_id == two.document_id
    assert (
        one.document_id != load_document(first, source="other/note.txt")[0].document_id
    )
    first.write_text("changed", encoding="utf-8")
    assert (
        one.document_id != load_document(first, source="corpus/note.txt")[0].document_id
    )


def test_bom_and_uppercase_extension(tmp_path: Path) -> None:
    path = tmp_path / "TEXT.TXT"
    path.write_bytes(b"\xef\xbb\xbfUnicode: caf\xc3\xa9")
    assert load_document(path, source=path.name)[0].content == "Unicode: café"


def test_empty_document(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_bytes(b"")
    assert load_document(path, source=path.name)[0].content == ""


def test_unsupported_format() -> None:
    with pytest.raises(UnsupportedFormatError):
        load_document(Path("image.png"), source="image.png")


def test_malformed_pdf(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a PDF")
    with pytest.raises(PdfReadError):
        load_document(path, source=path.name)


def test_invalid_utf8_and_unreadable_source(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(UnicodeDecodeError):
        load_document(path, source=path.name)
    with pytest.raises(OSError):
        load_document(tmp_path / "missing.txt", source="missing.txt")


def test_encrypted_pdf_is_explicitly_rejected(tmp_path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.encrypt("synthetic-password")
    path = tmp_path / "encrypted.pdf"
    writer.write(path)
    with pytest.raises(ValueError, match="Encrypted"):
        load_document(path, source=path.name)


@pytest.mark.parametrize("source", ["/absolute.txt", "C:/private/a.txt", "../a.txt"])
def test_nonportable_sources_are_rejected(source: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        load_document(Path("unused.txt"), source=source)
