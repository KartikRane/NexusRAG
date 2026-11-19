"""Cosine retrieval guarded by corpus and encoding compatibility."""

import math
from pathlib import Path

from nexus_rag.config import Settings
from nexus_rag.embeddings.base import Embedder, validate_vectors
from nexus_rag.embeddings.chunks import read_chunks
from nexus_rag.embeddings.encoder import SentenceTransformerEncoder
from nexus_rag.ingestion.models import FileType, validate_source
from nexus_rag.retrieval.models import RetrievedChunk, index_fingerprint
from nexus_rag.retrieval.qdrant_store import QdrantStore
from nexus_rag.retrieval.vector_store import VectorStore


class DenseRetriever:
    def __init__(
        self,
        settings: Settings,
        *,
        encoder: Embedder | None = None,
        store: VectorStore | None = None,
        chunks_file: Path | None = None,
        allow_partial: bool = False,
    ) -> None:
        self.settings = settings
        self.encoder = encoder or SentenceTransformerEncoder(settings)
        self.store = store
        self.owns_store = store is None
        self.chunks_file = chunks_file
        self.allow_partial = allow_partial

    def __enter__(self) -> "DenseRetriever":
        return self

    def __exit__(self, *arguments: object) -> None:
        self.close()

    def close(self) -> None:
        if self.owns_store and self.store is not None:
            self.store.close()
            self.store = None

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source: str | None = None,
        file_type: FileType | None = None,
        page_number: int | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query must contain non-whitespace text")
        limit = self.settings.retrieval_top_k if top_k is None else top_k
        threshold = (
            self.settings.retrieval_score_threshold
            if score_threshold is None
            else score_threshold
        )
        if type(limit) is not int or limit <= 0:
            raise ValueError("top_k must be a positive integer")
        if threshold is not None and (
            not math.isfinite(threshold) or not -1 <= threshold <= 1
        ):
            raise ValueError("score_threshold must be finite and within [-1, 1]")
        if source is not None:
            validate_source(source)
        if file_type is not None and file_type not in ("pdf", "md", "txt"):
            raise ValueError("Unsupported file_type filter")
        if page_number is not None and (
            type(page_number) is not int or page_number < 1
        ):
            raise ValueError("page_number must be a positive integer")
        if self.store is None:
            self.store = QdrantStore(self.settings.local_qdrant_path)
        manifest = self.store.read_manifest(self.settings.qdrant_collection_name)
        if manifest is None or manifest.state != "ready":
            raise ValueError(
                "No completed index available; run index or recover with --rebuild."
            )
        corpus = read_chunks(
            self.chunks_file or self.settings.processed_data_dir / "chunks.jsonl",
            allow_partial=self.allow_partial,
        )
        if corpus.fingerprint != manifest.corpus_fingerprint:
            raise ValueError(
                "Corpus changed since indexing; use index --rebuild before searching"
            )
        if (
            index_fingerprint(corpus.fingerprint, self.encoder.spec)
            != manifest.index_fingerprint
        ):
            raise ValueError(
                "Embedding configuration is incompatible; match settings or rebuild."
            )
        self.store.validate_collection(
            manifest.physical_collection, self.encoder.spec.dimension
        )
        if self.store.count(manifest.physical_collection) != manifest.point_count:
            raise ValueError("Index point count changed; use --rebuild")
        vector = validate_vectors(
            self.encoder.embed_query(query).reshape(1, -1),
            1,
            manifest.embedding.dimension,
        )[0]
        matches = self.store.search(
            manifest.physical_collection,
            vector,
            top_k=limit,
            score_threshold=threshold,
            source=source,
            file_type=file_type,
            page_number=page_number,
        )
        expected = {chunk.chunk_id: chunk for chunk in corpus.chunks}
        for _, chunk in matches:
            if expected.get(chunk.chunk_id) != chunk:
                raise ValueError(
                    "Stored payload differs from current corpus; use --rebuild"
                )
        return [
            RetrievedChunk(rank=index, score=score, chunk=chunk)
            for index, (score, chunk) in enumerate(matches, 1)
        ]
