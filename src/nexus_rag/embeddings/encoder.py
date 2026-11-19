"""Lazy Sentence Transformers adapter; no model loading during imports."""

from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from nexus_rag.config import Settings
from nexus_rag.embeddings.base import EmbeddingSpec, Vectors, validate_vectors

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class InputTooLongError(ValueError):
    """An input would be silently truncated without validation."""


class SentenceTransformerEncoder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: SentenceTransformer | None = None
        self._spec: EmbeddingSpec | None = None

    def _load_backend(self) -> tuple["SentenceTransformer", str]:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        snapshot = snapshot_download(
            repo_id=self.settings.embedding_model_name,
            revision=self.settings.embedding_model_revision,
            cache_dir=str(self.settings.model_cache_dir),
            local_files_only=self.settings.embedding_offline,
            token=False,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "README.md"],
        )
        model = SentenceTransformer(
            snapshot,
            device=self.settings.embedding_device,
            local_files_only=True,
            trust_remote_code=False,
            token=False,
            model_kwargs={"use_safetensors": True},
        )
        return model, Path(snapshot).name

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            model, revision = self._load_backend()
        except Exception as error:
            raise ValueError(
                f"Cannot load embedding model ({type(error).__name__}). "
                "Check model/revision and cache. For offline mode, download all "
                "artifacts first using --no-offline; verify local backend support."
            ) from error
        get_dimension = getattr(model, "get_embedding_dimension", None)
        dimension = (
            get_dimension()
            if get_dimension is not None
            else model.get_sentence_embedding_dimension()
        )
        limits = [int(model.max_seq_length)]
        tokenizer_limit = int(model.tokenizer.model_max_length)
        if 0 < tokenizer_limit < 1_000_000:
            limits.append(tokenizer_limit)
        limit = min(limits)
        if not dimension or limit <= 0:
            raise ValueError("Model did not provide valid dimension/sequence length")
        model.max_seq_length = limit
        self._spec = EmbeddingSpec(
            model_name=self.settings.embedding_model_name,
            requested_revision=self.settings.embedding_model_revision,
            resolved_revision=revision,
            dimension=dimension,
            max_sequence_length=limit,
            device=self.settings.embedding_device,
            library_versions={
                name: version(name)
                for name in (
                    "sentence-transformers",
                    "transformers",
                    "torch",
                    "tokenizers",
                    "numpy",
                )
            },
        )
        self._model = model

    @property
    def spec(self) -> EmbeddingSpec:
        self._ensure_loaded()
        assert self._spec is not None
        return self._spec

    def validate_texts(self, texts: Sequence[str], identifiers: Sequence[str]) -> None:
        if len(texts) != len(identifiers):
            raise ValueError("Each embedding input requires an identifier")
        if any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs must contain non-whitespace text")
        self._ensure_loaded()
        assert self._model is not None
        limit = self.spec.max_sequence_length
        oversized: list[str] = []
        for start in range(0, len(texts), self.settings.embedding_batch_size):
            batch = list(texts[start : start + self.settings.embedding_batch_size])
            encoded = self._model.tokenizer(
                batch,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for index, tokens in enumerate(encoded["input_ids"], start):
                if len(tokens) > limit:
                    oversized.append(f"{identifiers[index]} ({len(tokens)} tokens)")
        if oversized:
            raise InputTooLongError(
                f"Inputs exceed the {limit}-token limit including special tokens: "
                + ", ".join(oversized)
                + ". Re-ingest with smaller --chunk-size and --chunk-overlap; "
                "shorten an oversized query. No input was embedded or truncated."
            )

    def embed_documents(
        self, texts: Sequence[str], identifiers: Sequence[str]
    ) -> Vectors:
        self.validate_texts(texts, identifiers)
        if not texts:
            return np.empty((0, self.spec.dimension), dtype=np.float32)
        assert self._model is not None
        values = self._model.encode(
            list(texts),
            batch_size=self.settings.embedding_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            prompt="",
            precision="float32",
        )
        return validate_vectors(values, len(texts), self.spec.dimension)

    def embed_query(self, query: str) -> Vectors:
        if not query.strip():
            raise ValueError("Query must contain non-whitespace text")
        return self.embed_documents([query], ["query"])[0]
