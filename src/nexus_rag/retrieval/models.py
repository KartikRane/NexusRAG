"""Typed search results and authoritative index lifecycle metadata."""

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from nexus_rag.embeddings.base import EmbeddingSpec
from nexus_rag.ingestion.models import DocumentChunk


class RetrievedChunk(BaseModel):
    rank: int = Field(gt=0)
    score: float = Field(allow_inf_nan=False)
    chunk: DocumentChunk


class IndexManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    state: Literal["building", "ready", "failed"]
    logical_collection: str
    physical_collection: str
    previous_collection: str | None = None
    corpus_fingerprint: str
    index_fingerprint: str
    embedding: EmbeddingSpec
    distance: Literal["Cosine"] = "Cosine"
    point_count: int = Field(ge=0)
    error: str | None = None


def index_fingerprint(corpus: str, spec: EmbeddingSpec) -> str:
    payload = {
        "schema": 1,
        "corpus": corpus,
        "embedding": spec.model_dump(),
        "distance": "Cosine",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
