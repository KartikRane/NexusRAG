"""Test the adapter's tokenizer and inference contracts without model downloads."""

import numpy as np
import pytest

from nexus_rag.config import Settings
from nexus_rag.embeddings.encoder import InputTooLongError, SentenceTransformerEncoder


class TokenizerDouble:
    model_max_length = 8

    def __call__(self, texts, **kwargs):
        assert kwargs["truncation"] is False
        assert kwargs["add_special_tokens"] is True
        return {"input_ids": [list(range(len(text.split()) + 2)) for text in texts]}


class BackendDouble:
    max_seq_length = 6
    tokenizer = TokenizerDouble()

    def __init__(self):
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        assert kwargs["normalize_embeddings"] is True
        assert kwargs["prompt"] == ""
        return np.tile(np.array([0.6, 0.8, 0], dtype=np.float32), (len(texts), 1))


@pytest.fixture
def adapter(monkeypatch):
    backend = BackendDouble()
    loads = []

    def load(self):
        loads.append(True)
        return backend, "a" * 40

    monkeypatch.setattr(SentenceTransformerEncoder, "_load_backend", load)
    encoder = SentenceTransformerEncoder(Settings(embedding_batch_size=2))
    return encoder, backend, loads


def test_lazy_initialization_batching_and_dynamic_dimensions(adapter):
    encoder, backend, loads = adapter
    assert loads == []
    vectors = encoder.embed_documents(
        ["one", "two words", "three small words"], ["a", "b", "c"]
    )
    assert loads == [True]
    assert vectors.shape == (3, 3)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1, 1])
    assert encoder.spec.max_sequence_length == 6
    assert encoder.spec.resolved_revision == "a" * 40
    assert backend.calls[0][1]["batch_size"] == 2
    assert encoder.embed_query("one") == pytest.approx(vectors[0])
    assert loads == [True]


def test_special_tokens_are_counted_and_oversize_never_encoded(adapter):
    encoder, backend, _ = adapter
    assert encoder.embed_query("one two three four").shape == (3,)
    calls_before = len(backend.calls)
    with pytest.raises(InputTooLongError, match="chunk-deadbeef.*7 tokens"):
        encoder.embed_documents(["one two three four five"], ["chunk-deadbeef"])
    assert len(backend.calls) == calls_before
    with pytest.raises(InputTooLongError, match="query"):
        encoder.embed_query("one two three four five")
    assert len(backend.calls) == calls_before


def test_whitespace_queries_fail_without_initialization(adapter):
    encoder, backend, loads = adapter
    with pytest.raises(ValueError, match="Query"):
        encoder.embed_query(" \n")
    assert not loads
    assert not backend.calls


def test_empty_batch_and_identifier_mismatch(adapter):
    encoder, backend, _ = adapter
    assert encoder.embed_documents([], []).shape == (0, 3)
    assert not backend.calls
    with pytest.raises(ValueError, match="identifier"):
        encoder.embed_documents(["one"], [])


def test_model_loading_error_is_actionable(monkeypatch):
    def unavailable(self):
        raise OSError("synthetic unavailable cache")

    monkeypatch.setattr(SentenceTransformerEncoder, "_load_backend", unavailable)
    encoder = SentenceTransformerEncoder(Settings(embedding_offline=True))
    with pytest.raises(ValueError, match="cache.*offline"):
        encoder.embed_query("query")
