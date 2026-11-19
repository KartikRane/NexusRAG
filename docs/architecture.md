# NexusRAG architecture

## Implemented boundary

Phase 1 provides packaging, settings, locking, tests, and tooling. Phase 2 ingests
local PDF/Markdown/TXT into normalized, provenance-rich chunks. Phase 3A generates
local dense sentence embeddings, persists verified Qdrant snapshots, and returns
ranked chunks with cosine scores. No answer generation, hybrid retrieval,
reranking, agents, API, frontend, or formal evaluation is implemented.

```mermaid
flowchart TD
    DOC[Local documents] --> ING[Load, normalize, character chunk]
    ING --> JSON[chunks.jsonl + ingestion report]
    JSON --> VALID[Schema + tokenizer validation]
    VALID --> ENC[Lazy shared sentence encoder]
    ENC --> BUILD[Batch vectors + original payloads]
    BUILD --> DB[Local Qdrant snapshot]
    DB --> VERIFY[Exact count/identity verification]
    VERIFY --> READY[Atomic ready manifest]
    Q[Query + filters] --> CHECK[Current corpus and encoding checks]
    READY --> CHECK
    CHECK --> QE[Same encoder, unit query vector]
    QE --> SEARCH[Cosine search]
    DB --> SEARCH
    SEARCH --> RESULT[Ranked original chunks + scores]
```

## Module boundaries

| Module | Responsibility |
| --- | --- |
| `config` | Single typed configuration mechanism for all phases |
| `ingestion/*` | Existing source loaders, normalization, character chunks, provenance, reports |
| `embeddings/base` | Embedding protocol, encoding identity, numerical validation |
| `embeddings/encoder` | Lazy tokenizer/Sentence Transformers adapter and token-limit checks |
| `embeddings/chunks` | Strict JSONL/report validation and corpus fingerprinting |
| `embeddings/indexing` | Batch indexing, lifecycle orchestration, verification, reports |
| `retrieval/models` | Typed results and authoritative index manifest |
| `retrieval/vector_store` | Small storage protocol |
| `retrieval/qdrant_store` | Local Qdrant adapter, UUID points, payloads, filters, manifests |
| `retrieval/dense_retriever` | Query validation, compatibility guards, ranked chunk results |
| `json_io` | Shared atomic JSON writing for index metadata/reports |
| `vector_cli`, module `__main__` files | CLI options, settings construction, presentation, exit codes |

Core modules do not depend on CLI parsing or future HTTP/frontend layers.
Sentence Transformers and Qdrant remain localized adapters. Protocols allow fake
encoders in offline tests without introducing a dependency-injection framework.
Imports do not initialize models or contact external services.

## Provenance and identity

Existing `DocumentChunk` remains the single chunk schema. Sources stay relative
to the corpus; PDF pages remain one-based; offsets remain half-open normalized
Unicode character offsets. Qdrant stores the full record. UUIDv5 point IDs are
derived from original SHA-256 chunk IDs, which remain in payloads.

The corpus fingerprint covers canonical full payloads, not merely IDs. Encoding
identity includes the resolved model commit and relevant configuration/library
versions. A ready manifest records the active physical snapshot. Input or encoder
changes require an explicit rebuild/new logical collection. Rebuilds retain old
collections, publish only verified data, and expose failed/incomplete states.
Search rereads current input to reject stale indexes after document deletion or
modification. See [retrieval.md](retrieval.md) for lifecycle and failure details.

## Runtime and reproducibility

Python 3.12, uv, and the installed `src` layout remain unchanged. CPU PyTorch
wheels are selected on Windows/Linux. Working Pydantic versions remain locked;
Windows security policy is unchanged. Public model artifacts are cached locally,
with offline-only loading available after download. Model custom code is disabled.

Application data, default Qdrant storage, and model caches are ignored by Git.
All ordinary tests use original fixtures and deterministic fake embeddings with
local databases. `scripts/semantic_smoke.py` is a separate opt-in real-model test
and records actual results; it is not a formal retrieval benchmark.

## Planned boundaries

| Planned capability | Intended owner |
| --- | --- |
| Hybrid search and reranking | `retrieval` |
| Evidence-grounded answers and citations | `generation` |
| Stateful routing, grading, bounded correction | `agents` |
| Reproducible retrieval/answer quality measurement | `evaluation` |
| Application interfaces | `api` and a later frontend |

Later workflows may retrieve, grade evidence, generate answers, and retry with a
bounded budget. These workflows and dependencies remain out of Phase 3A scope.
The current local implementation is synchronous, single-writer, and intended as
a transparent baseline rather than a production serving deployment.
