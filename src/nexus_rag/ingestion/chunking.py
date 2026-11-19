"""Deterministic natural-boundary character windows with exact overlap."""

import copy
import hashlib
import re

from nexus_rag.config import validate_chunk_parameters
from nexus_rag.ingestion.models import Document, DocumentChunk, stable_id


def _choose_end(text: str, start: int, size: int, overlap: int) -> int:
    limit = min(start + size, len(text))
    if limit == len(text):
        return limit
    # Avoid tiny natural-boundary chunks and ensure end - overlap > start.
    lower = start + max(size // 2, overlap + 1)
    for separator in ("\n\n", "\n"):
        position = text.rfind(separator, lower, limit)
        if position >= 0:
            return position + len(separator)
    boundaries = list(re.finditer(r"\s+", text[lower:limit]))
    if boundaries:
        return lower + boundaries[-1].end()
    return limit


def chunk_document(
    document: Document, *, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[DocumentChunk]:
    """Slice normalized content without trimming or losing substantive text.

    Overlap is exactly chunk_overlap code points between adjacent windows.
    Natural boundaries select ends only. Whitespace-only windows are omitted,
    so emitted chunks separated by blank windows may have less overlap.
    """
    validate_chunk_parameters(chunk_size, chunk_overlap)
    text = document.content
    normalized_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    metadata = copy.deepcopy(document.metadata)
    metadata.update(
        normalized_sha256=normalized_hash,
        normalization="conservative-v1",
        chunking="character-v1",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(text):
        end = _choose_end(text, start, chunk_size, chunk_overlap)
        content = text[start:end]
        if content.strip():
            index = len(chunks)
            chunks.append(
                DocumentChunk(
                    chunk_id=stable_id(
                        "chunk-v1",
                        document.document_id,
                        document.page_number,
                        normalized_hash,
                        chunk_size,
                        chunk_overlap,
                        index,
                        start,
                        end,
                    ),
                    document_id=document.document_id,
                    source=document.source,
                    filename=document.filename,
                    file_type=document.file_type,
                    page_number=document.page_number,
                    chunk_index=index,
                    content=content,
                    character_count=len(content),
                    start_offset=start,
                    end_offset=end,
                    metadata=copy.deepcopy(metadata),
                )
            )
        if end == len(text):
            break
        start = end - chunk_overlap
    return chunks
