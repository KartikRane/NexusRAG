"""Persistent local Qdrant adapter; no server or remote inference."""

import re
from collections.abc import Sequence
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from nexus_rag.embeddings.base import Vectors, validate_vectors
from nexus_rag.ingestion.models import DocumentChunk, FileType
from nexus_rag.json_io import write_json
from nexus_rag.retrieval.models import IndexManifest


def point_id(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, "nexus-rag:chunk:" + chunk_id))


class QdrantStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._manifests: dict[str, IndexManifest] = {}
        self.client = QdrantClient(path=str(path)) if path else QdrantClient(":memory:")

    def __enter__(self) -> "QdrantStore":
        return self

    def __exit__(self, *arguments: object) -> None:
        self.close()

    def close(self) -> None:
        self.client.close()

    def _manifest_path(self, collection: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", collection):
            raise ValueError("Invalid logical collection name")
        assert self.path is not None
        return self.path / ".nexusrag" / f"{collection}.json"

    def read_manifest(self, collection: str) -> IndexManifest | None:
        if self.path is None:
            return self._manifests.get(collection)
        path = self._manifest_path(collection)
        if not path.exists():
            return None
        return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def write_manifest(self, manifest: IndexManifest) -> None:
        if self.path is None:
            self._manifests[manifest.logical_collection] = manifest.model_copy(
                deep=True
            )
        else:
            write_json(self._manifest_path(manifest.logical_collection), manifest)

    def create_collection(self, collection: str, dimension: int) -> None:
        if self.client.collection_exists(collection):
            self.validate_collection(collection, dimension)
            return
        self.client.create_collection(
            collection,
            vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE
            ),
        )

    def validate_collection(self, collection: str, dimension: int) -> None:
        if not self.client.collection_exists(collection):
            raise ValueError("Index collection is missing; run indexing with --rebuild")
        vectors = self.client.get_collection(collection).config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise ValueError("Expected one unnamed dense vector per point")
        if vectors.size != dimension or vectors.distance != models.Distance.COSINE:
            raise ValueError(
                "Collection dimension/distance is incompatible; use a new collection"
            )

    def upsert(
        self, collection: str, chunks: Sequence[DocumentChunk], vectors: Vectors
    ) -> None:
        info = self.client.get_collection(collection).config.params.vectors
        if not isinstance(info, models.VectorParams):
            raise ValueError("Expected unnamed vectors")
        values = validate_vectors(vectors, len(chunks), info.size)
        self.client.upsert(
            collection,
            points=[
                models.PointStruct(
                    id=point_id(chunk.chunk_id),
                    vector=vector.tolist(),
                    payload=chunk.model_dump(mode="json"),
                )
                for chunk, vector in zip(chunks, values, strict=True)
            ],
            wait=True,
        )

    def count(self, collection: str) -> int:
        return self.client.count(collection, exact=True).count

    def point_ids(self, collection: str) -> set[str]:
        identifiers: set[str] = set()
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            identifiers.update(str(record.id) for record in records)
            if offset is None:
                break
        return identifiers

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
    ) -> list[tuple[float, DocumentChunk]]:
        filters = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in (
                ("source", source),
                ("file_type", file_type),
                ("page_number", page_number),
            )
            if value is not None
        ]
        response = self.client.query_points(
            collection,
            query=vector.tolist(),
            limit=top_k,
            query_filter=models.Filter(must=filters) if filters else None,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return sorted(
            [
                (float(point.score), DocumentChunk.model_validate(point.payload))
                for point in response.points
            ],
            key=lambda result: (-result[0], result[1].chunk_id),
        )
