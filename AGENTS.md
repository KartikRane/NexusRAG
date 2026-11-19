# Development instructions

## Scope and honesty

- NexusRAG implements Phase 1 foundations and Phase 2 local ingestion.
- Ingestion supports PDF/Markdown/TXT, normalization, chunks, JSONL, and a CLI.
- Embeddings, retrieval, generation, agents, API, and evaluation remain planned.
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
uv run --locked pytest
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
Use pypdf for extraction; do not introduce OCR or model dependencies prematurely.
Preserve the working locked Pydantic versions unless an upgrade is required.
