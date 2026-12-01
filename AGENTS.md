# Development instructions

## Scope and honesty

- NexusRAG implements Phases 1, 2, 3A, and 3B: foundations through baseline RAG.
- Ingestion supports PDF/Markdown/TXT, normalization, chunks, JSONL, and a CLI.
- Embeddings and local Qdrant cosine retrieval are implemented.
- Baseline generation is implemented and mock-verified; live Ollama needs setup.
- Hybrid search, reranking, agents, API, and evaluation remain planned.
- Follow the user's requested phase. Do not implement later milestones, install
  the entire proposed stack, or describe placeholders as working features.
- Inspect existing code, documentation, Git status, and relevant configuration
  before editing. Preserve valid files and unrelated user changes.
- Do not commit or push unless explicitly requested.
- Never expose secrets, commit `.env` or private datasets, or invent benchmark
  results. Report actual commands and failures accurately.

## Python and dependencies

- Target Python 3.12 and keep the `src/nexus_rag` layout.
- Use uv and `pyproject.toml`; keep `uv.lock` tracked and synchronized.
- Runtime dependencies go in `project.dependencies`; developer tools go in the
  `dev` dependency group. Add dependencies only for implemented functionality.
- Use type annotations, simple functions and classes, and explicit module
  boundaries. Avoid speculative abstractions and import-time side effects.
- Construct `Settings` at an application boundary. Keep configuration separate
  from service initialization and pass settings or needed values explicitly.
- Keep domain logic independent of HTTP/frontend code. Localize external
  integrations to adapters within the module responsible for that capability.

## Repository conventions

- `ingestion`: document loading, normalization, chunking, and provenance.
- `embeddings`: embedding model adapters.
- `retrieval`: storage adapters, search, and reranking.
- `generation`: grounded answers and citations.
- `agents`: state, routing, grading, and bounded corrective orchestration.
- `evaluation`: reproducible retrieval/answer assessment.
- `api`: application interface; no core processing logic.
- Keep notebooks exploratory; reusable code belongs in the package.
- Keep raw/processed data local; retain `.gitkeep` files for empty directories.

## Validation and documentation

Run from the repository root after relevant changes:

```sh
uv sync --locked
uv run --locked python -m pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Use `uv lock` deliberately when dependencies change, then rerun the checks.
Add meaningful tests for changed behavior. Isolate settings tests from the
process environment, local dotenv files, network access, and private datasets.
Do not add `src` to `PYTHONPATH` to hide packaging errors.

Keep README.md and docs/architecture.md consistent with implemented behavior.
Explain material design decisions and report remaining limitations and exact
validation outcomes. Do not claim a check passed unless it actually ran.

For ingestion changes, preserve corpus-relative POSIX sources, deterministic IDs,
one-based PDF pages, and zero-based half-open normalized character offsets.
Test coverage, failure reports, CLI exit statuses, and repeated-run output stability.
Use pypdf for extraction; OCR requires a separately scoped phase.
Preserve the working locked Pydantic versions unless an upgrade is required.

For dense indexing/retrieval changes:
- Keep ordinary tests offline with deterministic fake encoders and local Qdrant.
- Never load/download a model at import time or enable remote custom model code.
- Count special tokens and fail oversized inputs rather than silently truncating.
- Keep CPU PyTorch sources and existing Pydantic locks unless a change is needed.
- Preserve full DocumentChunk payloads and deterministic UUIDv5 point IDs.
- Validate corpus, actual model revision, dimensions, encoding identity, and Cosine
  configuration. Never mix incompatible embeddings in an active collection.
- Require explicit rebuilds for changed/incomplete indexes. Create fresh snapshots,
  retain old collections, and publish ready state only after exact verification.
- Never silently delete collections or expose building/failed states as searchable.
- Use the opt-in real-model command `uv run --locked python scripts/semantic_smoke.py`
  separately; it downloads weights on first use. Report actual scores honestly.
- Keep docs/embeddings.md and docs/retrieval.md aligned with current behavior.

For baseline generation changes:
- Reuse DenseRetriever and RetrievedChunk; do not replace retrieval with wrappers.
- Use lazy ChatOllama, versioned LangChain prompts, and structured ModelAnswer.
- Keep system rules, questions, and untrusted evidence separate. Never re-template
  document content or claim prompts provide universal injection resistance.
- Budget full messages, schema overhead, and output reservation. Estimates are
  explicitly approximate; do not report them as actual generation token usage.
- Keep whole evidence blocks, deduplicate IDs, and record exclusions.
- Resolve citations from included evidence in application code. Reject unknown,
  missing, or inconsistent IDs. Citation integrity is not semantic faithfulness.
- Empty/filtered/budget-empty context abstains without generation. Operational
  failures must remain distinct from insufficient evidence; never fall back to mocks.
- Disable external tracing for generation calls. Do not install Ollama, pull large
  models, use paid APIs, or change security policy without the required authorization.
- Ordinary tests use fake LLMs and local/mock transports; no runtime is required.
- The opt-in `scripts/baseline_rag_smoke.py` preserves every case and writes a
  blocked report with null results when Ollama is absent. Never fabricate answers.
- Keep docs/generation.md, docs/baseline_rag.md, README, and architecture accurate.
- On this Windows setup use `python -m pytest` if the executable launcher is blocked.
