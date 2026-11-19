"""Verified snapshot builds, explicit rebuilds, and idempotent reuse."""

from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from nexus_rag.config import Settings
from nexus_rag.embeddings.base import Embedder, EmbeddingSpec, validate_vectors
from nexus_rag.embeddings.chunks import read_chunks
from nexus_rag.embeddings.encoder import SentenceTransformerEncoder
from nexus_rag.json_io import write_json
from nexus_rag.retrieval.models import IndexManifest, index_fingerprint
from nexus_rag.retrieval.qdrant_store import QdrantStore, point_id
from nexus_rag.retrieval.vector_store import VectorStore


class IndexingReport(BaseModel):
    status: Literal["completed", "reused", "failed"] = "failed"
    input_chunks: int = 0
    indexed_chunks: int = 0
    embedding: EmbeddingSpec | None = None
    batch_size: int
    device: str
    distance: Literal["Cosine"] = "Cosine"
    collection_name: str
    physical_collection: str | None = None
    corpus_fingerprint: str | None = None
    embedding_duration_seconds: float = 0.0
    indexing_duration_seconds: float = 0.0
    total_duration_seconds: float = 0.0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IndexingError(RuntimeError):
    def __init__(self, report: IndexingReport) -> None:
        self.report = report
        super().__init__("; ".join(report.errors))


def index_chunks(
    settings: Settings,
    *,
    chunks_file: Path | None = None,
    rebuild: bool = False,
    allow_partial: bool = False,
    encoder: Embedder | None = None,
    store: VectorStore | None = None,
) -> IndexingReport:
    started = perf_counter()
    report = IndexingReport(
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
        collection_name=settings.qdrant_collection_name,
    )
    report_path = settings.processed_data_dir / "indexing_report.json"
    owns_store = store is None
    manifest: IndexManifest | None = None
    building = False
    try:
        corpus = read_chunks(
            chunks_file or settings.processed_data_dir / "chunks.jsonl",
            allow_partial=allow_partial,
        )
        report.input_chunks = len(corpus.chunks)
        report.corpus_fingerprint = corpus.fingerprint
        report.warnings = corpus.warnings
        encoder = encoder or SentenceTransformerEncoder(settings)
        identifiers = [chunk.chunk_id for chunk in corpus.chunks]
        texts = [chunk.content for chunk in corpus.chunks]
        encoder.validate_texts(texts, identifiers)
        report.embedding = encoder.spec
        fingerprint = index_fingerprint(corpus.fingerprint, encoder.spec)
        store = store or QdrantStore(settings.local_qdrant_path)
        previous = store.read_manifest(settings.qdrant_collection_name)
        expected_ids = {point_id(identifier) for identifier in identifiers}
        if previous is not None and not rebuild:
            if previous.state != "ready" or previous.index_fingerprint != fingerprint:
                raise ValueError(
                    "Index incomplete or changed; use --rebuild or a new --collection."
                )
            store.validate_collection(
                previous.physical_collection, encoder.spec.dimension
            )
            if (
                store.count(previous.physical_collection) != len(identifiers)
                or store.point_ids(previous.physical_collection) != expected_ids
            ):
                raise ValueError("Index point set is inconsistent; use --rebuild")
            report.physical_collection = previous.physical_collection
            report.indexed_chunks = len(identifiers)
            report.status = "reused"
        else:
            physical = settings.qdrant_collection_name + "__" + uuid4().hex
            manifest = IndexManifest(
                state="building",
                logical_collection=settings.qdrant_collection_name,
                physical_collection=physical,
                previous_collection=previous.physical_collection if previous else None,
                corpus_fingerprint=corpus.fingerprint,
                index_fingerprint=fingerprint,
                embedding=encoder.spec,
                point_count=len(identifiers),
            )
            store.write_manifest(manifest)
            building = True
            report.physical_collection = physical
            indexing_started = perf_counter()
            store.create_collection(physical, encoder.spec.dimension)
            report.indexing_duration_seconds += perf_counter() - indexing_started
            for start in range(0, len(texts), settings.embedding_batch_size):
                end = start + settings.embedding_batch_size
                embedding_started = perf_counter()
                vectors = validate_vectors(
                    encoder.embed_documents(texts[start:end], identifiers[start:end]),
                    len(texts[start:end]),
                    encoder.spec.dimension,
                )
                report.embedding_duration_seconds += perf_counter() - embedding_started
                indexing_started = perf_counter()
                store.upsert(physical, corpus.chunks[start:end], vectors)
                report.indexing_duration_seconds += perf_counter() - indexing_started
                report.indexed_chunks += len(texts[start:end])
            if (
                store.count(physical) != len(identifiers)
                or store.point_ids(physical) != expected_ids
            ):
                raise ValueError(
                    "Final indexed point set does not match the input corpus"
                )
            report.status = "completed"
        report.total_duration_seconds = perf_counter() - started
        if building and manifest is not None:
            store.write_manifest(manifest.model_copy(update={"state": "ready"}))
        write_json(report_path, report)
        return report
    except Exception as error:
        report.status = "failed"
        message = (
            str(error)
            if isinstance(error, ValueError)
            else f"{type(error).__name__}: indexing failed; inspect the exception cause"
        )
        report.errors.append(message)
        report.total_duration_seconds = perf_counter() - started
        if building and manifest is not None and store is not None:
            try:
                store.write_manifest(
                    manifest.model_copy(update={"state": "failed", "error": message})
                )
            except OSError:
                report.warnings.append(
                    "Could not save failed state; building marker may remain."
                )
        try:
            write_json(report_path, report)
        except OSError:
            report.warnings.append("Could not save indexing report.")
        raise IndexingError(report) from error
    finally:
        if owns_store and store is not None:
            store.close()
