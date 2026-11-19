# Intended architecture

## Implementation boundary

Phase 1 implements only package installation, typed settings, and development
checks. Every RAG module below is a documentation-only package. This document
records design intent; it does not describe working integrations or stable APIs.

## Intended data flow

The offline indexing path will load documents, normalize content, split it into
chunks, preserve source metadata, generate embeddings, and store searchable
representations. The online path will route or transform a query, retrieve and
rerank candidates, grade evidence, and generate a grounded answer with citations.
An agent workflow may request additional retrieval when evidence is insufficient.
Retries must be bounded; insufficient evidence should produce an explicit outcome
instead of an unsupported answer.

## Module responsibilities

| Module | Intended responsibility | Boundary |
| --- | --- | --- |
| `config` | Typed application settings | Implemented; no clients, filesystem creation, or logging setup |
| `ingestion` | Load, normalize, and chunk documents; preserve provenance | No answer generation or HTTP handling |
| `embeddings` | Adapt embedding providers and generate vectors | No query policy or UI coupling |
| `retrieval` | Adapt vector storage, search, combine results, and rerank | No agent control flow or answer rendering |
| `generation` | Generate answers supported by evidence and citations | No direct ingestion or storage management |
| `agents` | Coordinate state, query routing, grading, and bounded correction | Call modules rather than duplicate their logic |
| `evaluation` | Measure retrieval and answer quality on versioned datasets | No fabricated metrics or hidden production side effects |
| `api` | Validate requests and expose application workflows | Keep domain logic independent of FastAPI |

The planned Streamlit frontend will consume application workflows through an
interface chosen in its own phase; its location and contracts are not defined yet.
External integrations should remain localized to adapters inside their owning
module. Introduce explicit interfaces when a concrete integration requires them,
rather than adding speculative base classes now.

## State, provenance, and evidence

Future workflows should carry document and chunk identifiers, source locations,
retrieval scores, and relevant processing metadata. Agent state should capture
the query, evidence, grading decisions, retry count, and answer. Citation and
chunk contracts will be specified during ingestion and retrieval implementation.
No schema for these future objects is implemented in Phase 1.

## Configuration and dependency direction

`Settings` uses Pydantic Settings with the `NEXUS_RAG_` prefix. Callers explicitly
construct settings at application startup and pass required values to modules.
Package imports do not initialize settings, download models, create directories,
or contact external systems. Relative paths and `.env` use the process working
directory; the documented development entry point is the repository root.

Core processing should not depend on application interfaces. Integrations will
translate external types into project-owned data contracts as those contracts
become necessary. HTTP and frontend layers will depend on workflows, not the
reverse. LangGraph belongs in orchestration, Qdrant in retrieval, and model
providers in embedding/generation adapters.

## Engineering foundation

- The `src` layout requires installing the package, reducing accidental imports
  from the repository root. Tests use the installed distribution without a
  `PYTHONPATH` override.
- `pyproject.toml` owns metadata, dependency groups, Pytest, and Ruff settings.
  Hatchling builds the distribution; uv manages environments and the lockfile.
- Only Python 3.12 is supported in this phase. `.python-version` selects its
  minor version, while `uv.lock` locks application and development dependencies.
- Configuration tests isolate both environment variables and the working
  directory so a developer's `.env` cannot change expected defaults.
- Raw and processed data stay local and untracked. Tests will use small,
  intentional fixtures instead of private documents.

## Future operational concerns

Evaluation datasets, Ragas metrics, Langfuse tracing, FastAPI, Streamlit,
containers, and GitHub Actions are deferred. Each will be introduced with its
own dependencies, tests, and documented operational requirements. No external
services, credentials, model downloads, or benchmark runs are needed for Phase 1.
