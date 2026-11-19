"""Offline contracts and end-to-end tests with real local Qdrant and fake vectors."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import models

from nexus_rag.config import Settings
from nexus_rag.embeddings.base import EmbeddingSpec, validate_vectors
from nexus_rag.embeddings.chunks import corpus_fingerprint, read_chunks
from nexus_rag.embeddings.indexing import IndexingError, index_chunks
from nexus_rag.ingestion.pipeline import ingest
from nexus_rag.retrieval.dense_retriever import DenseRetriever
from nexus_rag.retrieval.qdrant_store import QdrantStore, point_id

FIXTURES = Path(__file__).parent / "fixtures" / "documents"


class FakeEncoder:
    """Deterministic test double; its output is never reported as a real model."""

    def __init__(self, revision="test-revision"):
        self.spec = EmbeddingSpec(
            model_name="test-only",
            requested_revision=revision,
            resolved_revision=revision,
            dimension=3,
            max_sequence_length=256,
            device="cpu",
            backend="test-only",
        )
        self.batches = []

    def validate_texts(self, texts, identifiers):
        if any(len(text.split()) + 2 > self.spec.max_sequence_length for text in texts):
            raise ValueError(
                "Oversized test input; re-ingest with smaller --chunk-size"
            )

    def embed_documents(self, texts, identifiers):
        self.validate_texts(texts, identifiers)
        self.batches.append(list(identifiers))
        vectors = []
        for text in texts:
            text = text.lower()
            vector = np.array(
                [
                    0.1 + text.count("vector") + text.count("embedding"),
                    0.1 + text.count("agent") + text.count("workflow"),
                    0.1 + text.count("retriev") + text.count("protocol"),
                ],
                dtype=np.float32,
            )
            vectors.append(vector / np.linalg.norm(vector))
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query):
        return self.embed_documents([query], ["query"])[0]


@pytest.fixture
def configuration(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURES, raw)
    configuration = Settings(
        raw_data_dir=raw,
        processed_data_dir=tmp_path / "processed",
        embedding_batch_size=2,
    )
    assert not ingest(configuration).has_errors
    return configuration


def test_chunk_reader_preserves_provenance_and_fingerprint(configuration):
    path = configuration.processed_data_dir / "chunks.jsonl"
    corpus = read_chunks(path)
    assert len(corpus.chunks) == 4
    assert corpus.warnings == []
    assert corpus.fingerprint == corpus_fingerprint(list(reversed(corpus.chunks)))
    assert [c.page_number for c in corpus.chunks if c.file_type == "pdf"] == [1, 2]
    assert any("日本語" in c.content for c in corpus.chunks)


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "empty",
        "malformed",
        "blank",
        "duplicate",
        "missing_field",
        "bad_offset",
        "bad_id",
        "wrong_type",
    ],
)
def test_invalid_jsonl_is_rejected(configuration, kind):
    path = configuration.processed_data_dir / "chunks.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    if kind == "missing":
        path.unlink()
    elif kind == "empty":
        path.write_text("", encoding="utf-8")
    elif kind == "malformed":
        path.write_text(lines[0] + "\n{bad json", encoding="utf-8")
    elif kind == "blank":
        path.write_text("\n", encoding="utf-8")
    elif kind == "duplicate":
        path.write_text("\n".join([*lines, lines[0]]), encoding="utf-8")
    else:
        record = json.loads(lines[0])
        if kind == "missing_field":
            del record["metadata"]
        elif kind == "bad_offset":
            record["end_offset"] = 99999
        elif kind == "bad_id":
            record["chunk_id"] = ""
        elif kind == "wrong_type":
            record["chunk_index"] = "0"
        path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        read_chunks(path)


def test_unreadable_jsonl_is_explicit(configuration, monkeypatch):
    path = configuration.processed_data_dir / "chunks.jsonl"
    original = Path.open

    def denied(candidate, *args, **kwargs):
        if candidate == path:
            raise PermissionError("synthetic denial")
        return original(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(ValueError, match="PermissionError"):
        read_chunks(path)


def test_partial_ingestion_requires_opt_in(configuration):
    (configuration.raw_data_dir / "broken.pdf").write_bytes(b"broken")
    assert ingest(configuration).failed_files == 1
    path = configuration.processed_data_dir / "chunks.jsonl"
    with pytest.raises(ValueError, match="allow-partial"):
        read_chunks(path)
    assert read_chunks(path, allow_partial=True).warnings
    with QdrantStore() as store:
        with pytest.raises(IndexingError):
            index_chunks(configuration, encoder=FakeEncoder(), store=store)
        assert (
            index_chunks(
                configuration, encoder=FakeEncoder(), store=store, allow_partial=True
            ).status
            == "completed"
        )


def test_report_mismatch_and_missing_report(configuration):
    report_path = configuration.processed_data_dir / "ingestion_report.json"
    value = json.loads(report_path.read_text())
    value["total_chunks"] += 1
    report_path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="count"):
        read_chunks(configuration.processed_data_dir / "chunks.jsonl")
    report_path.unlink()
    assert read_chunks(configuration.processed_data_dir / "chunks.jsonl").warnings


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_batch_size", 0),
        ("embedding_device", "automatic"),
        ("embedding_model_name", ""),
        ("embedding_model_revision", ""),
        ("qdrant_collection_name", "../unsafe"),
        ("retrieval_top_k", 0),
        ("retrieval_score_threshold", 1.1),
        ("retrieval_score_threshold", float("nan")),
    ],
)
def test_embedding_settings_validation(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_database_default_follows_processed_directory(tmp_path):
    settings = Settings(processed_data_dir=tmp_path)
    assert settings.embedding_device == "cpu"
    assert settings.retrieval_top_k == 5
    assert settings.local_qdrant_path == tmp_path / "qdrant"


@pytest.mark.parametrize(
    "values",
    [
        [[1, 0]],
        [[float("nan"), 0, 0]],
        [[float("inf"), 0, 0]],
        [[0, 0, 0]],
        [[2, 0, 0]],
    ],
)
def test_invalid_vectors_are_rejected(values):
    with pytest.raises(ValueError):
        validate_vectors(values, 1, 3)


def test_point_identity_is_stable_uuid5():
    assert point_id("a" * 64) == point_id("a" * 64)
    assert point_id("a" * 64) != point_id("b" * 64)
    assert UUID(point_id("a" * 64)).version == 5


def test_qdrant_cosine_upsert_filtering_and_payload(configuration):
    chunks = read_chunks(configuration.processed_data_dir / "chunks.jsonl").chunks
    vectors = np.array(
        [[1, 0, 0], [0.6, 0.8, 0], [0, 0, 1], [-1, 0, 0]], dtype=np.float32
    )
    with QdrantStore() as store:
        store.create_collection("test", 3)
        store.create_collection("test", 3)
        store.upsert("test", chunks, vectors)
        store.upsert("test", chunks, vectors)
        assert store.count("test") == 4
        assert store.point_ids("test") == {point_id(chunk.chunk_id) for chunk in chunks}
        query = np.array([1, 0, 0], dtype=np.float32)
        results = store.search("test", query, top_k=3)
        assert [chunk.chunk_id for _, chunk in results] == [
            c.chunk_id for c in chunks[:3]
        ]
        assert [score for score, _ in results] == pytest.approx([1, 0.6, 0])
        assert results[0][1] == chunks[0]
        assert len(store.search("test", query, top_k=4, score_threshold=0.5)) == 2
        filtered = store.search(
            "test", query, top_k=4, source="agents.pdf", file_type="pdf", page_number=2
        )
        assert len(filtered) == 1
        assert filtered[0][1] == chunks[1]
        assert store.search("test", query, top_k=4, source="absent.txt") == []
        with pytest.raises(ValueError, match="incompatible"):
            store.validate_collection("test", 4)
        with pytest.raises(ValueError, match="missing"):
            store.validate_collection("missing", 3)
        store.client.create_collection(
            "dot",
            vectors_config=models.VectorParams(size=3, distance=models.Distance.DOT),
        )
        with pytest.raises(ValueError, match="incompatible"):
            store.validate_collection("dot", 3)
        store.create_collection("empty", 3)
        assert store.search("empty", query, top_k=5) == []


def test_index_batches_idempotency_and_persistence(configuration):
    encoder = FakeEncoder()
    first = index_chunks(configuration, encoder=encoder)
    assert first.status == "completed"
    assert first.input_chunks == first.indexed_chunks == 4
    assert [len(batch) for batch in encoder.batches] == [2, 2]
    encoder.batches.clear()
    second = index_chunks(configuration, encoder=encoder)
    assert second.status == "reused"
    assert first.physical_collection == second.physical_collection
    assert encoder.batches == []
    # Indexing owns/closes its local client. This opens a fresh persistent client.
    with DenseRetriever(configuration, encoder=encoder) as retriever:
        results = retriever.search("vector embeddings", top_k=2)
        assert len(results) == 2
        assert results[0].chunk.source == "nested/embeddings.txt"
        assert [result.rank for result in results] == [1, 2]
        assert results[0].score >= results[1].score
        assert retriever.search("vectors", source="absent.txt") == []
        assert len(retriever.search("agents", file_type="pdf", page_number=1)) == 1
        assert retriever.search("vector embeddings", score_threshold=1.0) == []


@pytest.mark.parametrize("query", ["", " \t\n"])
def test_invalid_query_rejected_without_model_or_database(tmp_path, query):
    with DenseRetriever(Settings(processed_data_dir=tmp_path)) as retriever:
        with pytest.raises(ValueError, match="Query"):
            retriever.search(query)
    assert not (tmp_path / "qdrant").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"top_k": 0},
        {"score_threshold": float("nan")},
        {"score_threshold": -2},
        {"source": "../outside.txt"},
        {"page_number": 0},
        {"file_type": "html"},
    ],
)
def test_invalid_retrieval_options(configuration, options):
    with DenseRetriever(configuration, encoder=FakeEncoder()) as retriever:
        with pytest.raises(ValueError):
            retriever.search("query", **options)


def test_missing_index_is_explicit(configuration):
    with DenseRetriever(configuration, encoder=FakeEncoder()) as retriever:
        with pytest.raises(ValueError, match="No completed index"):
            retriever.search("query")


def test_changed_deleted_corpus_requires_rebuild_and_removes_stale_results(
    configuration,
):
    first = index_chunks(configuration, encoder=FakeEncoder())
    (configuration.raw_data_dir / "rag.md").unlink()
    ingest(configuration)
    with DenseRetriever(configuration, encoder=FakeEncoder()) as retriever:
        with pytest.raises(ValueError, match="Corpus changed"):
            retriever.search("RAG")
    with pytest.raises(IndexingError, match="rebuild"):
        index_chunks(configuration, encoder=FakeEncoder())
    rebuilt = index_chunks(configuration, encoder=FakeEncoder(), rebuild=True)
    assert rebuilt.indexed_chunks == 3
    assert rebuilt.physical_collection != first.physical_collection
    with QdrantStore(configuration.local_qdrant_path) as store:
        assert store.count(first.physical_collection) == 4  # retained, never deleted
        assert store.count(rebuilt.physical_collection) == 3
    with DenseRetriever(configuration, encoder=FakeEncoder()) as retriever:
        assert retriever.search("RAG", source="rag.md") == []


def test_incompatible_model_revision_is_rejected(configuration):
    index_chunks(configuration, encoder=FakeEncoder())
    with pytest.raises(IndexingError, match="rebuild"):
        index_chunks(configuration, encoder=FakeEncoder("changed-revision"))
    with DenseRetriever(
        configuration, encoder=FakeEncoder("changed-revision")
    ) as retriever:
        with pytest.raises(ValueError, match="incompatible"):
            retriever.search("query")


@pytest.mark.parametrize("failure", ["dimension", "nan", "later_batch"])
def test_failed_build_never_becomes_searchable_and_can_be_rebuilt(
    configuration, failure
):
    class BrokenEncoder(FakeEncoder):
        def embed_documents(self, texts, identifiers):
            if failure == "later_batch" and self.batches:
                raise RuntimeError("synthetic encoder failure")
            values = super().embed_documents(texts, identifiers)
            if failure == "dimension":
                return values[:, :2]
            if failure == "nan":
                values[0, 0] = np.nan
            return values

    with pytest.raises(IndexingError) as error:
        index_chunks(configuration, encoder=BrokenEncoder())
    assert error.value.report.status == "failed"
    report = json.loads(
        (configuration.processed_data_dir / "indexing_report.json").read_text()
    )
    assert report["status"] == "failed"
    with QdrantStore(configuration.local_qdrant_path) as store:
        manifest = store.read_manifest(configuration.qdrant_collection_name)
        assert manifest.state == "failed"
    with DenseRetriever(configuration, encoder=FakeEncoder()) as retriever:
        with pytest.raises(ValueError, match="No completed index"):
            retriever.search("query")
    with pytest.raises(IndexingError, match="rebuild"):
        index_chunks(configuration, encoder=FakeEncoder())
    assert (
        index_chunks(configuration, encoder=FakeEncoder(), rebuild=True).status
        == "completed"
    )


def test_cli_help_and_failure_exit_codes(tmp_path):
    for module in ("nexus_rag.embeddings", "nexus_rag.retrieval"):
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_rag.embeddings",
            "index",
            "--processed-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert "Cannot read chunk JSONL" in result.stderr
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_rag.retrieval",
            "search",
            "--query",
            "q",
            "--top-k",
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2


def test_cli_index_search_json_and_filters(configuration, monkeypatch, capsys):
    from nexus_rag.embeddings import __main__ as index_cli
    from nexus_rag.retrieval import __main__ as search_cli

    actual_index = index_cli.index_chunks
    monkeypatch.setattr(
        index_cli,
        "index_chunks",
        lambda settings, **kwargs: actual_index(
            settings, encoder=FakeEncoder(), **kwargs
        ),
    )
    common = [
        "--processed-dir",
        str(configuration.processed_data_dir),
        "--batch-size",
        "2",
    ]
    assert index_cli.main(["index", *common]) == 0
    assert "COMPLETED" in capsys.readouterr().out
    monkeypatch.setattr(
        search_cli,
        "DenseRetriever",
        lambda settings, **kwargs: DenseRetriever(
            settings, encoder=FakeEncoder(), **kwargs
        ),
    )
    assert (
        search_cli.main(
            [
                "search",
                *common,
                "--query",
                "vector embeddings",
                "--top-k",
                "1",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"][0]["chunk"]["source"] == "nested/embeddings.txt"
    assert (
        search_cli.main(
            [
                "search",
                *common,
                "--query",
                "agents",
                "--file-type",
                "pdf",
                "--page-number",
                "2",
            ]
        )
        == 0
    )
    assert "page=2" in capsys.readouterr().out


def test_oversized_corpus_fails_before_creating_collection(configuration):
    encoder = FakeEncoder()
    encoder.spec = encoder.spec.model_copy(update={"max_sequence_length": 1})
    with QdrantStore() as store:
        with pytest.raises(IndexingError, match="smaller --chunk-size"):
            index_chunks(configuration, encoder=encoder, store=store)
        assert store.client.get_collections().collections == []
        assert store.read_manifest(configuration.qdrant_collection_name) is None


def test_failed_ready_publication_is_marked_failed(configuration, monkeypatch):
    with QdrantStore() as store:
        original = store.write_manifest

        def fail_ready(manifest):
            if manifest.state == "ready":
                raise OSError("synthetic publication failure")
            original(manifest)

        monkeypatch.setattr(store, "write_manifest", fail_ready)
        with pytest.raises(IndexingError):
            index_chunks(configuration, encoder=FakeEncoder(), store=store)
        assert (
            store.read_manifest(configuration.qdrant_collection_name).state == "failed"
        )
        report = json.loads(
            (configuration.processed_data_dir / "indexing_report.json").read_text()
        )
        assert report["status"] == "failed"


def test_failed_report_write_does_not_leave_active_success(configuration, monkeypatch):
    with QdrantStore() as store:

        def denied(*args):
            raise PermissionError("synthetic report failure")

        monkeypatch.setattr("nexus_rag.embeddings.indexing.write_json", denied)
        with pytest.raises(IndexingError) as error:
            index_chunks(configuration, encoder=FakeEncoder(), store=store)
        assert error.value.report.status == "failed"
        assert (
            store.read_manifest(configuration.qdrant_collection_name).state == "failed"
        )


def test_package_imports_do_not_load_torch_or_sentence_transformers():
    program = (
        "import sys; import nexus_rag.embeddings.encoder; "
        "import nexus_rag.retrieval.dense_retriever; "
        "assert 'torch' not in sys.modules; "
        "assert 'sentence_transformers' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_unicode_output_is_utf8_even_with_legacy_windows_encoding(
    configuration, json_output
):
    import os

    raw_record = (
        (configuration.processed_data_dir / "chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[2]
    )
    arguments = ["search", "--query", "café 日本語"]
    if json_output:
        arguments.append("--json")
    program = f"""
from contextlib import nullcontext
from types import SimpleNamespace
from nexus_rag.retrieval import __main__ as cli
from nexus_rag.retrieval.models import RetrievedChunk
from nexus_rag.ingestion.models import DocumentChunk
chunk = DocumentChunk.model_validate_json({raw_record!r})
result = RetrievedChunk(rank=1, score=0.5, chunk=chunk)
cli.DenseRetriever = lambda *args, **kwargs: nullcontext(
    SimpleNamespace(search=lambda *args, **kwargs: [result]))
raise SystemExit(cli.main({arguments!r}))
"""
    environment = dict(os.environ, PYTHONIOENCODING="cp1252")
    process = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        env=environment,
        timeout=30,
    )
    assert process.returncode == 0, process.stderr.decode("utf-8")
    output = process.stdout.decode("utf-8")
    assert "日本語" in output
    if json_output:
        payload = json.loads(output)
        assert payload["query"] == "café 日本語"
        assert payload["results"][0]["chunk"]["source"] == "nested/embeddings.txt"
