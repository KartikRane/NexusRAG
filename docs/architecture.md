# NexusRAG architecture

## Implemented boundary

Phase 1 provides packaging, settings, dependency locking, tests, and tooling.
Phase 2 implements synchronous local ingestion of PDF, Markdown, and TXT into
normalized text chunks with provenance. Embeddings, retrieval, generation,
agents, evaluation, HTTP services, and frontend remain planned.

```mermaid
flowchart TD
    CLI[CLI: settings + arguments] --> P[ingestion.pipeline]
    P --> L[loaders: UTF-8 text / pypdf pages]
    L --> D[Document records]
    D --> N[normalization]
    N --> C[character chunking]
    C --> DC[DocumentChunk records]
    DC --> S[storage: JSONL + report]
    P --> R[Structured statistics and issues]
    R --> S
    S -. Phase 3 .-> E[Embedding adapters]
```

## Ingestion module boundaries

| Module | Implemented responsibility |
| --- | --- |
| `config` | One settings mechanism; validates chunk sizes and environment defaults |
| `ingestion.models` | Typed documents, chunks, reports, issues, deterministic IDs |
| `ingestion.loaders` | Extension dispatch, original byte hashes, UTF-8/BOM and PDF page extraction |
| `ingestion.normalization` | Conservative newline/null/blank-line cleanup |
| `ingestion.chunking` | Bounded natural-boundary character windows and normalized offsets |
| `ingestion.pipeline` | Discovery, file outcomes, metadata flow, statistics, logging, export orchestration |
| `ingestion.storage` | UTF-8 serialization and staged per-file replacement |
| `ingestion.__main__` | Argument parsing, settings construction, logging setup, summary, exit codes |

Core functions do not depend on CLI argument parsing or initialize configuration
at import time. Pydantic validates records; pypdf is localized to the loader.
Storage receives records instead of owning processing. No framework registry,
abstract factory hierarchy, or speculative service layer is needed.

## Provenance contracts

`source` is a POSIX path relative to the input corpus, never a machine-specific
absolute path. A file ID hashes this source and the SHA-256 of its original bytes.
All PDF pages share that ID; one-based page numbers distinguish page records.
Normalized-content hashes, algorithm version tags, chunk configuration, index,
and offsets participate in chunk identity. See [ingestion.md](ingestion.md) for
exact contracts, overlap semantics, and statistical definitions.

## Intended downstream architecture

| Planned module | Responsibility | Boundary |
| --- | --- | --- |
| `embeddings` | Embedding provider adapters and vector generation | No HTTP or query policy |
| `retrieval` | Qdrant adapters, vector/hybrid search, reranking | No answer rendering or graph control flow |
| `generation` | Evidence-grounded answers and citations | No source ingestion or storage management |
| `agents` | LangGraph state, routing, grading, bounded correction | Compose processing modules |
| `evaluation` | Reproducible retrieval/answer measurements | No fabricated metrics |
| `api` | Validate requests and expose workflows | No core processing logic |

Future online workflows will transform a query, retrieve and rerank candidates,
grade evidence, and generate an answer with citations. Inadequate evidence may
trigger a bounded retry, followed by an explicit insufficient-evidence outcome.
These schemas and integrations have not been implemented. The planned frontend
will consume application workflows through an interface chosen in its own phase.

## Engineering and operational choices

The installed `src` package is tested without `PYTHONPATH` overrides. Python 3.12
and uv remain the runtime/environment choices. Only required dependencies are
installed. Existing Pydantic versions remain locked for compatibility with the
current Windows environment; no security policy changes are needed.

Raw and processed application data are ignored by Git; deterministic synthetic
fixtures live under `tests/fixtures/documents`. Tests run offline once dependencies
are installed. File failures preserve other successful files in partial exports;
directory-discovery and output errors are also explicit report issues. Each output
replacement is atomic, but the two outputs are not a transactional pair.

There is no concurrency, resource-limit enforcement, OCR, remote ingestion,
external API access, model inference, or vector storage. Future service and
observability layers must preserve these module boundaries and source contracts.
