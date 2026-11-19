"""Typed embedding contract and shared numerical validation."""

from collections.abc import Sequence
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

Vectors = NDArray[np.float32]


class EmbeddingSpec(BaseModel):
    """Encoding identity; cache paths and batch sizes are not semantic settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model_name: str
    requested_revision: str
    resolved_revision: str
    dimension: int = Field(gt=0)
    max_sequence_length: int = Field(gt=0)
    normalized: Literal[True] = True
    encoding: Literal["symmetric-no-prompt"] = "symmetric-no-prompt"
    device: str
    backend: str = "sentence-transformers"
    library_versions: dict[str, str] = Field(default_factory=dict)


class Embedder(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...

    def validate_texts(
        self, texts: Sequence[str], identifiers: Sequence[str]
    ) -> None: ...

    def embed_documents(
        self, texts: Sequence[str], identifiers: Sequence[str]
    ) -> Vectors: ...

    def embed_query(self, query: str) -> Vectors: ...


def validate_vectors(values: object, count: int, dimension: int) -> Vectors:
    """Reject incorrect shapes, NaN/Inf, zero vectors, and non-unit embeddings."""
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.shape != (count, dimension):
        raise ValueError(
            f"Embedding shape {vectors.shape} does not match ({count}, {dimension})"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain non-finite numerical values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4, rtol=1e-4):
        raise ValueError("Embeddings must be nonzero, L2-normalized vectors")
    return vectors
