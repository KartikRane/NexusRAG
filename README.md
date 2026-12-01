# NexusRAG

NexusRAG is an open-source AI engineering project for adaptive agentic
Retrieval-Augmented Generation (RAG) over technical documents, research papers,
and software documentation.

**Implemented: Phases 1, 2, 3A, and baseline Phase 3B.** NexusRAG ingests local
documents, preserves provenance, indexes dense embeddings in local Qdrant, and
orchestrates evidence-grounded structured generation through LangChain/ChatOllama.
Citation integrity, abstention, context budgeting, and operational failures are
tested offline. **Live LLM verification is blocked here because Ollama is absent.**
Phase 3C rechecked the environment and remains blocked; no LLM answers or generation performance are claimed. Hybrid search, reranking,
agents, evaluation, API, and frontend remain planned.

## Problem statement

Technical knowledge is scattered across papers, changing documentation, and
heterogeneous files. A useful question-answering system needs relevant evidence,
traceable answers, and explicit handling of retrieval failures. NexusRAG will
explore these challenges with reproducible processing and evaluation rather than
unsupported performance claims. The ingestion layer establishes provenance needed for
citations. The baseline generation layer builds on this evidence contract.

## Architecture

```mermaid
flowchart LR
    A[Local PDF / Markdown / TXT] --> B[Sorted discovery]
    B --> C[Format loaders]
    C --> D[Page-aware documents]
    D --> E[Conservative normalization]
    E --> F[Character chunks + provenance]
    F --> G[chunks.jsonl]
    F --> H[ingestion_report.json]
    G --> I[Validated dense embeddings]
    I --> J[Local Qdrant cosine retrieval]
    J --> K[Whole-block context budget + versioned prompt]
    K --> L[Local Ollama structured generation]
    L --> M[Citation validation + answer / abstention]
    M -. Planned .-> N[Advanced retrieval and agents]
```

See [architecture](docs/architecture.md) for system boundaries and
[ingestion](docs/ingestion.md) for contracts, algorithms, and error behavior.

## Technology stack

| Technology | Role | Status |
| --- | --- | --- |
| Python 3.12, uv, Hatchling | Runtime, environments, locking, packaging | Implemented |
| Pydantic, Pydantic Settings | Typed records and application configuration | Implemented |
| pypdf | Page-aware PDF text extraction | Implemented |
| Pytest, Ruff | Offline tests, linting, formatting | Implemented |
| LangChain Core, LangChain Ollama | Prompts, structured generation integration | Implemented; mock HTTP verified |
| Ollama + local Qwen2.5 | Generation runtime/model | Setup required here; live answers unverified |
| LangGraph | Stateful orchestration | Planned |
| Qdrant Client | Persistent local cosine search | Implemented |
| Hugging Face, Sentence Transformers | Cached local sentence embeddings | Implemented |
| CPU PyTorch, NumPy | Inference and vector validation | Implemented |
| FastAPI, Streamlit | REST API and frontend | Planned |
| Ragas, Langfuse | Evaluation and observability | Planned |
| Docker, Docker Compose, GitHub Actions | Deployment and CI | Planned |

Pydantic, Pydantic Settings, pypdf, NumPy, CPU PyTorch, Sentence Transformers,
Transformers, Hugging Face Hub, Qdrant Client, LangChain Core, and LangChain Ollama
support the implemented Python runtime. Ollama itself and its model are separate
manual setup steps.
Pytest and Ruff remain development dependencies; uv locks exact versions.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
from the repository root on Windows, macOS, or Linux:

```sh
uv python install 3.12
uv sync --locked
uv run --locked python -m pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m nexus_rag.ingestion --help
uv build
```

`uv sync --locked` creates `.venv` and installs the package in editable mode with
development dependencies. No activation is needed with `uv run`. Python support
is limited to 3.12; `.python-version` selects its minor version. `uv.lock` pins
resolved packages. Use `uv lock` deliberately for dependency changes, preserve
the working Pydantic versions unless necessary, and rerun checks. A runtime-only
installation uses `uv sync --locked --no-dev`.

If uv is installed outside PATH, invoke its executable by full path. In
PowerShell use `& 'path/to/uv.exe'` before the arguments above. No machine-specific
path is required by the project.

## Run ingestion

Place local documents under `data/raw/`, then run:

```sh
uv run --locked python -m nexus_rag.ingestion
```

Or use the tracked, original synthetic samples directly:

```sh
uv run --locked python -m nexus_rag.ingestion --input-dir tests/fixtures/documents --output-dir data/processed
```

Explicit chunking overrides:

```sh
uv run --locked python -m nexus_rag.ingestion --input-dir tests/fixtures/documents --chunk-size 240 --chunk-overlap 40
```

Supported extensions are `.pdf`, `.md`, and `.txt`, matched case-insensitively.
Nested directories are discovered in sorted corpus-relative path order. TXT and
Markdown use UTF-8 with optional BOM. PDFs produce separate page records with
one-based page numbers. Unsupported files and empty records produce warnings;
malformed, encrypted, undecodable, and unreadable files produce explicit errors.
Input and output directories must have non-overlapping ancestry.
The output directory is created automatically; only the input must already exist.

Outputs overwrite the previous run instead of appending:

- `data/processed/chunks.jsonl`: one complete `DocumentChunk` per line.
- `data/processed/ingestion_report.json`: counts, statistics, duration, and issues.

A record contains the following fields (abbreviated illustration; identifiers
and hashes in real output are full SHA-256 values):

```json
{
  "chunk_id": "<deterministic SHA-256>",
  "document_id": "<source + original file hash>",
  "source": "nested/embeddings.txt",
  "filename": "embeddings.txt",
  "file_type": "txt",
  "page_number": null,
  "chunk_index": 0,
  "content": "Vector embeddings",
  "character_count": 17,
  "start_offset": 0,
  "end_offset": 17,
  "metadata": {
    "file_sha256": "<original bytes hash>",
    "page_count": 1,
    "normalized_sha256": "<normalized record hash>",
    "normalization": "conservative-v1",
    "chunking": "character-v1",
    "chunk_size": 1000,
    "chunk_overlap": 200
  }
}
```

The CLI reports concise totals and returns `0` on completion (warnings allowed),
`1` on partial/failed processing or export, and `2` on invalid arguments,
settings, or directory layout. Partial successes are exported when file loading
fails. Consult the report and logs before consuming partial results.

## Run indexing and semantic search

After ingestion, download/cache the public baseline model and build an index:

```sh
uv run --locked python -m nexus_rag.embeddings index
uv run --locked python -m nexus_rag.retrieval search --query "What is retrieval-augmented generation?" --top-k 3
uv run --locked python -m nexus_rag.retrieval search --query "How do agents work?" --file-type pdf --page-number 1 --json
```

After caching, add `--offline` to index/search commands. To change the corpus or
encoding configuration, explicitly use `index --rebuild` or a new `--collection`.
Rebuilds create fresh snapshots and retain old collections. Incomplete builds
and stale corpus/configuration are rejected during search.

The initial model is `sentence-transformers/all-MiniLM-L6-v2`: 384-dimensional,
L2-normalized vectors, CPU default, effective limit 256 word pieces including
special tokens. Every document/query is tokenized without truncation before
embedding. Oversized chunks fail with IDs and re-ingestion instructions; reducing
character size is not a guaranteed token bound.

The same encoder configuration is used for queries and documents. Qdrant stores
full original chunk payloads with deterministic UUIDv5 point IDs. Cosine scores
are similarities, not confidence probabilities. Filters include source, file
type, and PDF page; optional `--score-threshold` and default top-K 5 are supported.

Indexing writes `data/processed/indexing_report.json`; the default database is
`data/processed/qdrant`, and model artifacts use `.cache/nexus_rag/models`.
Generated files/cache/database contents are ignored by Git. Keep custom paths
outside tracked source. Public weights are downloaded on first use; no paid API
or private credential is needed.

Run the separate real-model smoke test:

```sh
uv run --locked python scripts/semantic_smoke.py
uv run --locked python scripts/semantic_smoke.py --offline
```

It checks ingestion, actual embeddings, indexing, idempotency, database reopening,
and five sample queries, saving full results to
`data/processed/semantic_smoke_report.json`. Ordinary `pytest` tests use fake
encoders and local databases without network or model downloads. The recorded
smoke results include an imperfect RAG ranking and weak out-of-corpus matches;
they are not a formal quality benchmark.

See [embeddings](docs/embeddings.md) for token limits, revision pinning, caching,
settings, and compatibility; see [retrieval](docs/retrieval.md) for lifecycle,
filters, failure recovery, and actual ranked results. Use `index --help` and
`search --help` for all CLI overrides. If uv is outside PATH on this Windows
machine, use `& "$env:LOCALAPPDATA\NexusRAG\tools\bin\uv.exe"` in place of `uv`.
## Run baseline question answering

After manually installing/starting Ollama and approving a local model download:

```sh
ollama pull qwen2.5:1.5b-instruct
uv run --locked python -m nexus_rag.generation ask --query "What is retrieval-augmented generation?" --offline
uv run --locked python -m nexus_rag.generation ask --query "What is an agent?" --top-k 3 --model qwen2.5:1.5b-instruct --json --offline
uv run --locked python scripts/baseline_rag_smoke.py --offline
```

The pull is approximately 986 MB and has **not** been executed here. The Python
client package does not install Ollama or model weights. See the exact Windows
and Linux setup guidance in [baseline_rag.md](docs/baseline_rag.md).

The six-case smoke command writes `data/processed/baseline_rag_report.json`.
Currently it reports `verification=blocked`, all cases not executed, null answers,
and null per-question generation timings/usage because localhost:11434 is
unreachable. It never substitutes fake answers. Ordinary tests require no server,
model download, internet, or GPU. On this Windows setup use `python -m pytest`
because Application Control blocked the pytest.exe launcher; no policy changes
are needed for the standard Python module command.

Phase 3C adds reproducibility metadata to this report: prompt version, retrieval
configuration, corpus fingerprint, package versions, and saved index information.
Saved index metadata is explicitly not a fresh model/database verification.
Blocked cases retain null results, unevaluated citation checks, and unperformed
grounding reviews. See the [Phase 3C Windows setup and findings](docs/baseline_rag.md#phase-3c-runtime-recheck-and-reporting-stabilization)
before attempting live validation. No installation or model pull has been performed.
The pipeline reuses DenseRetriever and preserves its index consistency checks.
It selects complete deduplicated evidence blocks, builds separate system/question/
untrusted-context messages, requests a Pydantic structured answer, and resolves
citations in application code. Empty or fully excluded context abstains without
an LLM call. Network/parsing/citation failures are operational errors, not
insufficient-evidence answers.

Generator tokenization is not available: context estimates use conservative UTF-8
byte units plus framing/schema allowances and output reservation, explicitly
separate from actual token usage. A valid `[E1]` citation proves identifier
integrity, not semantic support. Prompts and JSON separation are safeguards, not
universal protection from hallucination or prompt injection.

See [generation.md](docs/generation.md) for the model/provider contract, prompt,
budgeting, structured schema, citations, settings, and limitations. The existing
[five-query semantic experiment](docs/retrieval.md) is preserved. The new
version-controlled six-case dataset adds answerability/supporting facts and a
false-premise question; it is a smoke fixture, not a benchmark.
## Configuration

Optionally copy `.env.example` to `.env` using `Copy-Item .env.example .env`
(PowerShell) or `cp .env.example .env` (macOS/Linux).

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `NEXUS_RAG_APP_NAME` | `NexusRAG` | Nonempty application name |
| `NEXUS_RAG_APP_ENV` | `development` | `development`, `test`, `staging`, `production` |
| `NEXUS_RAG_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `NEXUS_RAG_RAW_DATA_DIR` | `data/raw` | Existing input corpus |
| `NEXUS_RAG_PROCESSED_DATA_DIR` | `data/processed` | Output directory |
| `NEXUS_RAG_CHUNK_SIZE` | `1000` | Positive maximum characters |
| `NEXUS_RAG_CHUNK_OVERLAP` | `200` | Integer in `[0, chunk_size)` |
| `NEXUS_RAG_EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding baseline |
| `NEXUS_RAG_EMBEDDING_MODEL_REVISION` | `main` | Pin resolved SHA for reproducibility |
| `NEXUS_RAG_EMBEDDING_DEVICE` | `cpu` | Installed backend is CPU-compatible |
| `NEXUS_RAG_EMBEDDING_BATCH_SIZE` | `32` | Positive encoding/upsert batch size |
| `NEXUS_RAG_MODEL_CACHE_DIR` | `.cache/nexus_rag/models` | Cached public artifacts |
| `NEXUS_RAG_EMBEDDING_OFFLINE` | `false` | Restrict loading to cached files |
| `NEXUS_RAG_QDRANT_PATH` | `<processed_data_dir>/qdrant` | Persistent local storage |
| `NEXUS_RAG_QDRANT_COLLECTION_NAME` | `nexusrag` | Logical collection |
| `NEXUS_RAG_RETRIEVAL_TOP_K` | `5` | Positive result limit |
| `NEXUS_RAG_RETRIEVAL_SCORE_THRESHOLD` | unset | Optional finite cosine cutoff in `[-1, 1]` |
| `NEXUS_RAG_LLM_PROVIDER` | `ollama` | Implemented local provider |
| `NEXUS_RAG_LLM_MODEL` | `qwen2.5:1.5b-instruct` | Configured generation model |
| `NEXUS_RAG_OLLAMA_BASE_URL` | `http://localhost:11434` | Runtime origin, no credentials |
| `NEXUS_RAG_LLM_TEMPERATURE` | `0` | Finite value in `[0, 2]` |
| `NEXUS_RAG_LLM_REQUEST_TIMEOUT` | `120` | Positive HTTP timeout, seconds |
| `NEXUS_RAG_LLM_CONTEXT_WINDOW` | `8192` | Requested generator window |
| `NEXUS_RAG_LLM_CONTEXT_BUDGET` | `3000` | Approximate evidence units |
| `NEXUS_RAG_LLM_MAX_OUTPUT_TOKENS` | `512` | Reserved/requested output limit |

CLI overrides take precedence over environment variables, then the working
directory's `.env`, then defaults. The same settings can be constructed explicitly
using `from nexus_rag.config import Settings`. Importing the package does not load
settings or initialize services. Relative paths use the process working directory.
Settings alone do not create directories or configure logging.

Chunk ends prefer paragraphs, line breaks, whitespace, then hard character
boundaries in the later part of each window. Consecutive windows overlap by
exactly the configured number of Unicode code points. Whitespace-only windows
are omitted. Offsets are zero-based, half-open slices of the normalized text,
local to a file or PDF page. They are not byte offsets or PDF coordinates.

## Repository structure

```text
NexusRAG/
|-- src/nexus_rag/
|   |-- __init__.py
|   |-- config.py
|   |-- ingestion/
|   |   |-- __init__.py
|   |   |-- __main__.py
|   |   |-- models.py
|   |   |-- loaders.py
|   |   |-- normalization.py
|   |   |-- chunking.py
|   |   |-- pipeline.py
|   |   `-- storage.py
|   |-- embeddings/
|   |   |-- __init__.py
|   |   |-- __main__.py
|   |   |-- base.py
|   |   |-- encoder.py
|   |   |-- chunks.py
|   |   `-- indexing.py
|   |-- retrieval/
|   |   |-- __init__.py
|   |   |-- __main__.py
|   |   |-- models.py
|   |   |-- vector_store.py
|   |   |-- qdrant_store.py
|   |   `-- dense_retriever.py
|   |-- json_io.py
|   |-- vector_cli.py
|   |-- generation/
|   |   |-- __init__.py
|   |   |-- __main__.py
|   |   |-- base.py
|   |   |-- models.py
|   |   |-- prompts.py
|   |   |-- context.py
|   |   |-- citations.py
|   |   |-- ollama_provider.py
|   |   `-- pipeline.py
|   |-- agents/__init__.py
|   |-- evaluation/__init__.py
|   `-- api/__init__.py
|-- tests/
|   |-- fixtures/baseline_rag_cases.json
|   |-- fixtures/documents/
|   |   |-- agents.pdf
|   |   |-- rag.md
|   |   `-- nested/embeddings.txt
|   |-- conftest.py
|   |-- test_package.py
|   |-- test_config.py
|   |-- test_config_phase2.py
|   |-- test_loaders.py
|   |-- test_normalization.py
|   |-- test_chunking.py
|   |-- test_ingestion_pipeline.py
|   |-- test_semantic_retrieval.py
|   |-- test_sentence_encoder.py
|   `-- test_generation.py
|-- data/{raw,processed}/.gitkeep
|-- experiments/.gitkeep
|-- notebooks/.gitkeep
|-- scripts/
|   |-- .gitkeep
|   |-- semantic_smoke.py
|   `-- baseline_rag_smoke.py
|-- docs/{architecture,ingestion,embeddings,retrieval}.md
|-- docs/{generation,baseline_rag}.md
|-- .env.example
|-- .gitignore
|-- .python-version
|-- AGENTS.md
|-- LICENSE
|-- pyproject.toml
|-- uv.lock
`-- README.md
```

Application data remains untracked. Test fixtures are small, original documents
separate from application data. Agents, evaluation, and API packages remain placeholders.

## Limitations and roadmap

The baseline uses synchronous character-based ingestion, CPU sentence embeddings,
and exact local dense cosine retrieval. There is no OCR, remote corpus ingestion,
semantic/token-aware chunking, hybrid retrieval, reranking, or
agent workflow. PDF extraction quality and model language/domain coverage limit
results. Large corpora need future resource limits, efficient input validation,
and index maintenance. Local Qdrant is single-client; old snapshots are retained.

1. **Phase 1 complete:** packaging, settings, locking, tests, and tooling.
2. **Phase 2 complete:** local document ingestion, provenance, chunking, and CLI.
3. **Phase 3A complete:** validated embeddings, persistent Qdrant snapshots,
   idempotent indexing, cosine retrieval, filters, and real-model demonstration.
4. **Phase 3B implemented, live verification pending:** local structured generation,
   context budgeting, citations, abstention, CLI, and opt-in six-case report.
5. **Planned:** representative relevance evaluation, retrieval improvements,
   bounded agents, interfaces, and deployment.

No answer correctness, confidence calibration, or benchmark claims are made.

## License

[MIT](LICENSE).
