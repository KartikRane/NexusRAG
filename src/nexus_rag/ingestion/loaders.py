"""Local UTF-8 text/Markdown and strict, page-aware PDF loading."""

import hashlib
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from nexus_rag.ingestion.models import Document, FileType, stable_id, validate_source


class UnsupportedFormatError(ValueError):
    """The requested source format has no loader."""


def _text_pages(data: bytes) -> list[tuple[int | None, str]]:
    return [(None, data.decode("utf-8-sig"))]


def _pdf_pages(data: bytes) -> list[tuple[int | None, str]]:
    reader = PdfReader(BytesIO(data), strict=True)
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported")
    return [
        (index, page.extract_text() or "") for index, page in enumerate(reader.pages, 1)
    ]


LOADERS: dict[str, tuple[FileType, Callable[[bytes], list[tuple[int | None, str]]]]] = {
    ".txt": ("txt", _text_pages),
    ".md": ("md", _text_pages),
    ".pdf": ("pdf", _pdf_pages),
}


def load_document(path: Path, *, source: str) -> list[Document]:
    """Load all records atomically; propagate errors for the pipeline to report.

    The caller supplies a corpus-relative source. IDs depend on that source and
    the complete original file bytes, so every page shares the same file ID.
    """
    validate_source(source)
    extension = path.suffix.lower()
    if extension not in LOADERS:
        raise UnsupportedFormatError(f"Unsupported file extension: {extension}")
    data = path.read_bytes()
    file_hash = hashlib.sha256(data).hexdigest()
    document_id = stable_id("document-v1", source, file_hash)
    file_type, loader = LOADERS[extension]
    pages = loader(data)
    return [
        Document(
            document_id=document_id,
            source=source,
            filename=Path(source).name,
            file_type=file_type,
            content=content,
            page_number=page_number,
            metadata={"file_sha256": file_hash, "page_count": len(pages)},
        )
        for page_number, content in pages
    ]
