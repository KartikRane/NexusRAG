# NexusRAG

NexusRAG is an open-source AI engineering project for adaptive agentic
Retrieval-Augmented Generation (RAG) over technical documents, research papers,
and software documentation.

**Implemented: Phase 1 foundations and Phase 2 local document ingestion.** The
package loads PDF, Markdown, and TXT files, normalizes text, creates deterministic
metadata-rich chunks, and exports JSONL plus an ingestion report. Everything runs
locally without an LLM, external service, or paid API. Embeddings, search, agents,
answer generation, evaluation, API, and frontend remain planned.

## Problem statement

Technical knowledge is scattered across papers, changing documentation, and
heterogeneous files. A useful question-answering system needs relevant evidence,
traceable answers, and explicit handling of retrieval failures. NexusRAG will
explore these challenges with reproducible processing and evaluation rather than
unsupported performance claims. Phase 2 establishes the provenance needed for
future citations; it does not answer questions yet.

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
    G -. Phase 3 planned .-> I[Embedding generation]
    I -. Planned .-> J[Vector storage and retrieval]
    J -. Planned .-> K[Agent orchestration and grounded answers]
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
| LangChain, LangGraph | Integrations and stateful orchestration | Planned |
| Qdrant | Vector storage and search | Planned |
| Hugging Face, Sentence Transformers | Embeddings and reranking | Planned |
| FastAPI, Streamlit | REST API and frontend | Planned |
| Ragas, Langfuse | Evaluation and observability | Planned |
| Docker, Docker Compose, GitHub Actions | Deployment and CI | Planned |

Only Pydantic, Pydantic Settings, pypdf, and their dependencies are required at
runtime. Pytest and Ruff are development dependencies. No model stack is installed.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
from the repository root on Windows, macOS, or Linux:

```sh
uv python install 3.12
uv sync --locked
uv run --locked pytest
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
|   |-- embeddings/__init__.py
|   |-- retrieval/__init__.py
|   |-- generation/__init__.py
|   |-- agents/__init__.py
|   |-- evaluation/__init__.py
|   `-- api/__init__.py
|-- tests/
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
|   `-- test_ingestion_pipeline.py
|-- data/{raw,processed}/.gitkeep
|-- experiments/.gitkeep
|-- notebooks/.gitkeep
|-- scripts/.gitkeep
|-- docs/{architecture,ingestion}.md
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
separate from application data. Packages outside ingestion remain placeholders.

## Limitations and roadmap

Phase 2 performs character-based local ingestion only. There is no OCR, remote
scraping, password handling, semantic chunking, model download, vector database,
or LLM call. PDF layout, tables, formulas, and reading order depend on extraction
quality. Code indentation survives normalization, but chunk boundaries may split
code blocks. Processing is synchronous and holds extracted text/chunks in memory;
resource limits and concurrent writers are not supported. Each output file is
replaced atomically, but the pair is not a transaction.

1. **Phase 1 complete:** packaging, settings, locking, tests, and tooling.
2. **Phase 2 complete:** local loaders, normalization, provenance-aware chunks,
   JSONL/report storage, sample documents, and CLI.
3. **Phase 3 planned:** embedding generation, vector storage, baseline retrieval.
4. **Later:** hybrid search, reranking, query routing, bounded agent correction,
   grounded answers with citations, evaluation, interfaces, and deployment.

No benchmark or RAG answer-quality claims are made.

## License

[MIT](LICENSE).
