# NexusRAG

NexusRAG is an open-source AI engineering project for adaptive agentic
Retrieval-Augmented Generation (RAG) over technical documents, research papers,
and software documentation.

**Current status: Phase 1 foundation only.** The installable Python package,
typed configuration, development tooling, tests, and architecture documentation
are implemented. Document ingestion, retrieval, agents, answer generation,
services, and evaluation are planned; none are operational yet.

## Problem statement

Technical knowledge is spread across long papers, changing documentation, and
heterogeneous files. A useful question-answering system needs to find relevant
evidence, handle retrieval failures, and provide traceable answers. NexusRAG will
explore these challenges through measurable retrieval and grounded generation,
with explicit evaluation rather than unsupported performance claims.

## Planned architecture

```text
Documents -> ingestion -> chunks + metadata -> embeddings -> vector storage
                                                               |
User query -> query routing/transformation -> hybrid retrieval + reranking
                       ^                              |
                       |                       relevance grading
                       |                              |
                       +--- bounded corrective loop --+
                                                      |
                                        grounded generation + citations
                                                      |
                                               API / frontend

Evaluation and observability will measure the workflow across these stages.
```

This diagram describes the intended system, not an implemented pipeline.
See [docs/architecture.md](docs/architecture.md) for module boundaries.

## Technology stack

| Technology | Role | Status |
| --- | --- | --- |
| Python 3.12, uv | Runtime, environments, packaging, dependency locking | Configured |
| Pydantic Settings | Typed environment and dotenv configuration | Implemented |
| Pytest, Ruff | Tests, linting, formatting | Configured |
| LangChain, LangGraph | Integrations and stateful agent orchestration | Planned |
| Qdrant | Vector storage and search | Planned |
| Hugging Face, Sentence Transformers | Embedding models and reranking | Planned |
| FastAPI, Pydantic | REST interface and request/response validation | Planned; Pydantic is currently used by settings |
| Streamlit | Interactive frontend | Planned |
| Ragas | Retrieval and answer evaluation | Planned |
| Langfuse | Tracing and observability | Planned |
| Docker, Docker Compose, GitHub Actions | Deployment and CI | Planned |

Only Pydantic Settings and its dependencies are required at runtime in Phase 1.
Pytest and Ruff belong to the development dependency group.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
these commands from the repository root (PowerShell, macOS, or Linux):

```sh
uv python install 3.12
uv sync --locked
uv run --locked python -c "import nexus_rag; print(nexus_rag.__name__)"
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

`uv sync --locked` creates `.venv`, installs the package in editable mode, and
includes development dependencies. No environment activation is required when
using `uv run`. Python support is deliberately limited to 3.12 for this phase.
The minor version is pinned in `.python-version`; uv may select a newer 3.12
patch release. `uv.lock` records resolved package versions and must be committed
with dependency changes. Deliberately update dependencies using `uv lock`, then
rerun the checks. A runtime-only installation uses `uv sync --locked --no-dev`.

Optionally copy `.env.example` to `.env`:

```powershell
# PowerShell
Copy-Item .env.example .env
```

```sh
# macOS / Linux
cp .env.example .env
```

Create settings explicitly where needed; imports do not load configuration:

```python
from nexus_rag.config import Settings

settings = Settings()
print(settings.app_name)
```

| Environment variable | Default | Accepted values / type |
| --- | --- | --- |
| `NEXUS_RAG_APP_NAME` | `NexusRAG` | Nonempty string |
| `NEXUS_RAG_APP_ENV` | `development` | `development`, `test`, `staging`, `production` |
| `NEXUS_RAG_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `NEXUS_RAG_RAW_DATA_DIR` | `data/raw` | Filesystem path |
| `NEXUS_RAG_PROCESSED_DATA_DIR` | `data/processed` | Filesystem path |

For these settings, constructor arguments take precedence over process environment
variables, then `.env`, then defaults. `.env` is read from the current working
directory; unrelated dotenv keys are ignored. Relative data paths also use the
working directory. Run from the repository root for the documented defaults.
Settings validate values but do not create directories or configure logging.
Never commit `.env`, credentials, private documents, or generated datasets.

## Repository structure

```text
NexusRAG/
|-- src/nexus_rag/
|   |-- __init__.py
|   |-- config.py
|   |-- ingestion/__init__.py
|   |-- embeddings/__init__.py
|   |-- retrieval/__init__.py
|   |-- generation/__init__.py
|   |-- agents/__init__.py
|   |-- evaluation/__init__.py
|   `-- api/__init__.py
|-- tests/
|   |-- conftest.py
|   |-- test_package.py
|   `-- test_config.py
|-- data/
|   |-- raw/.gitkeep
|   `-- processed/.gitkeep
|-- experiments/.gitkeep
|-- notebooks/.gitkeep
|-- scripts/.gitkeep
|-- docs/architecture.md
|-- .env.example
|-- .gitignore
|-- .python-version
|-- AGENTS.md
|-- LICENSE
|-- pyproject.toml
|-- uv.lock
`-- README.md
```

Subpackages contain documentation-only placeholders. `.gitkeep` files preserve
empty workspace directories; local data contents are ignored by Git.

## Development roadmap

1. **Phase 1 (implemented):** packaging, configuration, dependency locking,
   tests, formatting, and architecture documentation.
2. **Phase 2 (planned):** document ingestion, normalization, chunking, and
   preservation of source metadata, with small deterministic fixtures.
3. **Planned:** embedding generation, Qdrant storage, and baseline retrieval.
4. **Planned:** hybrid search, reranking, query transformation, and routing.
5. **Planned:** stateful orchestration, relevance grading, and bounded correction.
6. **Planned:** grounded answer generation with citations and systematic evaluation.
7. **Planned:** REST API, frontend, observability, containers, and automated CI.

Future milestones will be scoped individually. No benchmark results or working
RAG capabilities are claimed by this foundation.

## License

[MIT](LICENSE).
