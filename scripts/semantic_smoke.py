"""Opt-in real-model functional smoke test; downloads public weights on first use.

Run: uv run --locked python scripts/semantic_smoke.py
After caching: uv run --locked python scripts/semantic_smoke.py --offline
This script is intentionally outside the default offline test suite.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from nexus_rag.config import Settings
from nexus_rag.embeddings.encoder import SentenceTransformerEncoder
from nexus_rag.embeddings.indexing import index_chunks
from nexus_rag.ingestion.pipeline import ingest
from nexus_rag.retrieval.dense_retriever import DenseRetriever
from nexus_rag.retrieval.qdrant_store import QdrantStore

QUERIES = [
    "What is retrieval-augmented generation?",
    "How do vector embeddings work?",
    "What is the role of an AI agent?",
    "What is the Model Context Protocol?",
    "How does photosynthesis work?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--processed-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    overrides = {"raw_data_dir": root / "tests" / "fixtures" / "documents"}
    if args.offline:
        overrides["embedding_offline"] = True
    if args.processed_dir:
        overrides["processed_data_dir"] = args.processed_dir
    settings = Settings(**overrides)
    ingestion = ingest(settings)
    if ingestion.has_errors:
        raise RuntimeError("Sample ingestion failed")
    encoder = SentenceTransformerEncoder(settings)
    print("Loading real model and indexing...", flush=True)
    first = index_chunks(settings, encoder=encoder, rebuild=args.rebuild)
    second = index_chunks(settings, encoder=encoder)
    if (
        second.status != "reused"
        or first.physical_collection != second.physical_collection
    ):
        raise RuntimeError("Idempotency verification failed")
    embedding = encoder.embed_query(QUERIES[0])
    searches = []
    with DenseRetriever(settings, encoder=encoder) as retriever:
        for query in QUERIES:
            results = retriever.search(query, top_k=3)
            searches.append(
                {
                    "query": query,
                    "results": [r.model_dump(mode="json") for r in results],
                }
            )
            print(
                query,
                [
                    (r.chunk.source, r.chunk.page_number, round(r.score, 6))
                    for r in results
                ],
                flush=True,
            )
    with DenseRetriever(settings, encoder=encoder) as retriever:
        reopened = retriever.search(QUERIES[0], top_k=3)
    if [r.model_dump(mode="json") for r in reopened] != searches[0]["results"]:
        raise RuntimeError("Persistent search verification failed")
    with QdrantStore(settings.local_qdrant_path) as store:
        manifest = store.read_manifest(settings.qdrant_collection_name)
        point_count = store.count(manifest.physical_collection)
        unique_ids = len(store.point_ids(manifest.physical_collection))
    output = {
        "kind": "real-model functional smoke test; not a benchmark",
        "ingestion": ingestion.model_dump(mode="json"),
        "first_indexing": first.model_dump(mode="json"),
        "repeated_indexing": second.model_dump(mode="json"),
        "embedding_example": {
            "query": QUERIES[0],
            "dimension": len(embedding),
            "norm": float(np.linalg.norm(embedding)),
            "first_ten": embedding[:10].tolist(),
        },
        "point_count": point_count,
        "unique_point_ids": unique_ids,
        "persistence_verified": True,
        "idempotency_verified": True,
        "manifest": manifest.model_dump(mode="json"),
        "searches": searches,
        "versions": {
            name: version(name)
            for name in (
                "sentence-transformers",
                "torch",
                "qdrant-client",
                "numpy",
                "transformers",
                "huggingface-hub",
                "pydantic",
                "pydantic-core",
            )
        },
    }
    path = settings.processed_data_dir / "semantic_smoke_report.json"
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved actual results:", path, flush=True)


if __name__ == "__main__":
    main()
