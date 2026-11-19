"""Verify bounded slices, overlap, coverage, identity, and progress."""

import pytest

from nexus_rag.ingestion.chunking import chunk_document
from nexus_rag.ingestion.models import Document, DocumentChunk


def document(text: str) -> Document:
    return Document(
        document_id="test-file",
        source="notes/test.md",
        filename="test.md",
        file_type="md",
        content=text,
        metadata={"custom": {"topic": "RAG"}},
    )


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)]
)
def test_invalid_chunk_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(document("text"), chunk_size=size, chunk_overlap=overlap)


@pytest.mark.parametrize(
    "text",
    [
        "abc" * 300,
        "word " * 250,
        "paragraph\n\n" * 120,
        "code\n    return café_日本語\n" * 50,
        "a" + " " * 300 + "b",
    ],
)
@pytest.mark.parametrize(("size", "overlap"), [(1, 0), (30, 0), (30, 6), (30, 29)])
def test_bounded_slices_cover_all_substantive_content(
    text: str, size: int, overlap: int
) -> None:
    chunks = chunk_document(document(text), chunk_size=size, chunk_overlap=overlap)
    coverage = set()
    for index, chunk in enumerate(chunks):
        assert 0 < len(chunk.content) <= size
        assert chunk.content.strip()
        assert chunk.content == text[chunk.start_offset : chunk.end_offset]
        assert chunk.character_count == chunk.end_offset - chunk.start_offset
        assert chunk.chunk_index == index
        coverage.update(range(chunk.start_offset, chunk.end_offset))
    assert all(
        index in coverage for index, char in enumerate(text) if not char.isspace()
    )
    assert all(
        a.start_offset < b.start_offset
        for a, b in zip(chunks, chunks[1:], strict=False)
    )
    assert all(
        a.end_offset < b.end_offset for a, b in zip(chunks, chunks[1:], strict=False)
    )


def test_exact_overlap_and_no_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxyz" * 5
    chunks = chunk_document(document(text), chunk_size=30, chunk_overlap=7)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.end_offset - current.start_offset == 7
        assert previous.content[-7:] == current.content[:7]
    without = chunk_document(document(text), chunk_size=30, chunk_overlap=0)
    assert "".join(chunk.content for chunk in without) == text


def test_natural_boundary_priority() -> None:
    text = "a" * 20 + "\n\n" + "b" * 4 + "\n" + "c" * 80
    chunks = chunk_document(document(text), chunk_size=30, chunk_overlap=2)
    assert chunks[0].end_offset == 22  # paragraph before a later line boundary


def test_short_empty_and_whitespace_documents() -> None:
    assert chunk_document(document("")) == []
    assert chunk_document(document(" " * 3000)) == []
    chunks = chunk_document(document("short"))
    assert len(chunks) == 1
    assert chunks[0].content == "short"


def test_determinism_provenance_and_independent_metadata() -> None:
    original = document("evidence\n" * 20)
    one = chunk_document(original, chunk_size=40, chunk_overlap=5)
    two = chunk_document(original, chunk_size=40, chunk_overlap=5)
    assert one == two
    assert len({chunk.chunk_id for chunk in one}) == len(one)
    assert all(chunk.source == original.source for chunk in one)
    assert all(chunk.document_id == original.document_id for chunk in one)
    assert all(chunk.metadata["custom"] == {"topic": "RAG"} for chunk in one)
    one[0].metadata["custom"]["topic"] = "changed"
    assert original.metadata["custom"] == {"topic": "RAG"}
    assert one[1].metadata["custom"] == {"topic": "RAG"}
    changed = chunk_document(original, chunk_size=40, chunk_overlap=6)
    assert changed[0].chunk_id != two[0].chunk_id


def test_page_numbers_disambiguate_chunk_ids() -> None:
    first = document("same text").model_copy(
        update={"file_type": "pdf", "page_number": 1}
    )
    second = first.model_copy(update={"page_number": 2})
    assert chunk_document(first)[0].chunk_id != chunk_document(second)[0].chunk_id
    assert chunk_document(second)[0].page_number == 2


def test_serialized_chunks_enforce_offsets() -> None:
    chunk = chunk_document(document("hello"))[0]
    assert DocumentChunk.model_validate_json(chunk.model_dump_json()) == chunk
    with pytest.raises(ValueError, match="offset"):
        DocumentChunk.model_validate({**chunk.model_dump(), "end_offset": 99})
