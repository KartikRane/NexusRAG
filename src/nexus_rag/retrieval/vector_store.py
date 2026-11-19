"""Typed storage boundary, independent of the database client."""

from collections.abc import Sequence
from typing import Protocol

from nexus_rag.embeddings.base import Vectors
from nexus_rag.ingestion.models import DocumentChunk, FileType
from nexus_rag.retrieval.models import IndexManifest


class VectorStore(Protocol):
    def read_manifest(self, collection: str) -> IndexManifest | None: ...
    def write_manifest(self, manifest: IndexManifest) -> None: ...
    def create_collection(self, collection: str, dimension: int) -> None: ...
    def validate_collection(self, collection: str, dimension: int) -> None: ...
    def upsert(
        self, collection: str, chunks: Sequence[DocumentChunk], vectors: Vectors
    ) -> None: ...
    def count(self, collection: str) -> int: ...
    def point_ids(self, collection: str) -> set[str]: ...
    def search(
        self,
        collection: str,
        vector: Vectors,
        *,
        top_k: int,
        score_threshold: float | None = None,
        source: str | None = None,
        file_type: FileType | None = None,
        page_number: int | None = None,
    ) -> list[tuple[float, DocumentChunk]]: ...
    def close(self) -> None: ...
