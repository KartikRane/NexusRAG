# Dense sentence embeddings

## Implemented scope

Phase 3A adds local dense embedding generation, strict token-length validation,
verified Qdrant indexing, and cosine retrieval. It does not generate answers,
train a model, or implement hybrid search, reranking, or agents.

## What an embedding represents

An embedding is a fixed-length numerical representation of text. A transformer
first produces contextual vectors for tokens. For the baseline model, its saved
Sentence Transformers modules pool token representations using an attention-mask
aware mean and produce a sentence vector. L2 normalization divides the result
by its Euclidean length. A nonzero normalized vector has norm approximately one;
its dot product with another normalized vector equals cosine similarity.

The baseline is
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
It provides a compact, CPU-compatible, English-oriented baseline: 384 output
dimensions with a default maximum of 256 word pieces. It is not a specialist
technical-domain model, and the Unicode loader tests do not establish multilingual
retrieval quality.

The adapter uses the same model, tokenizer, effective length limit, float32
precision, empty prompt, and normalization for both documents and queries.
It deliberately uses symmetric encoding rather than selecting different task
prompts. Configuring another model does not imply support for its custom code,
prompts, instruction format, or additional nontext dependencies.

## Lazy loading, revision, and caching

Importing the package or constructing `SentenceTransformerEncoder` does not import
PyTorch/Sentence Transformers, download weights, or initialize a model. The first
request for the encoding specification or vectors loads the backend once for that
encoder instance. Separate CLI processes each load their own model into memory.

The adapter downloads a public Hugging Face snapshot into the configured cache,
records its actual commit SHA, then initializes Sentence Transformers from that
local snapshot. This binds model/tokenizer/module files to one resolved revision.
Only JSON/text/Safetensors/model artifacts are requested; custom Python code is
not downloaded or trusted. Safetensors loading is required, and
`trust_remote_code=False` is explicit. No private Hub token is used.

Default cache: `.cache/nexus_rag/models` (Git-ignored). After a successful online
load, `--offline` restricts loading to cached artifacts. An incomplete cache still
fails explicitly. Windows can use copied cache files when symlinks are unavailable;
this needs more disk space and does not require changing security policy.

`main` is the configurable default revision, not an immutable model pin. For
repeatable future runs, set `NEXUS_RAG_EMBEDDING_MODEL_REVISION` to the resolved
commit in the indexing report. The real-model demonstration on 2026-11-19 resolved:

```text
1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

## Token limits: no silent truncation

A thousand characters are not necessarily fewer than 256 word pieces. The
adapter tokenizes each complete input with `add_special_tokens=True`,
`truncation=False`, and no padding before any inference. Its effective limit is
the smaller of the Sentence Transformers limit and a meaningful tokenizer limit.
Sentinel tokenizer limits are ignored. For MiniLM the measured limit is 256.

Oversized inputs raise `InputTooLongError` with affected chunk IDs or `query`,
token counts, and the limit. Indexing preflights every chunk before creating or
modifying a collection. Shorten an invalid query, or re-ingest documents with
smaller character windows, for example:

```sh
uv run --locked python -m nexus_rag.ingestion --chunk-size 600 --chunk-overlap 100
uv run --locked python -m nexus_rag.embeddings index --rebuild
```

The size above is illustrative, not a guarantee: tokenization still validates
all inputs. Token-aware chunking is deferred. Existing ingestion provenance and
character offsets remain unchanged.

## Settings and CLI

All options use the existing `Settings` class and `NEXUS_RAG_` prefix.

| Setting suffix | Default |
| --- | --- |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` |
| `EMBEDDING_MODEL_REVISION` | `main` |
| `EMBEDDING_DEVICE` | `cpu` |
| `EMBEDDING_BATCH_SIZE` | `32` |
| `MODEL_CACHE_DIR` | `.cache/nexus_rag/models` |
| `EMBEDDING_OFFLINE` | `false` |

Model name/revision must be nonempty, batch size positive, and device must use
`cpu`, `mps`, or `cuda[:index]` syntax. The installed Windows/Linux PyTorch wheels
are CPU-only. A CUDA device setting does not install or supply a GPU backend.

```sh
uv run --locked python -m nexus_rag.embeddings index --help
uv run --locked python -m nexus_rag.embeddings index
uv run --locked python -m nexus_rag.embeddings index --offline
uv run --locked python -m nexus_rag.embeddings index --batch-size 16 --collection experiment
```

Other overrides include `--processed-dir`, `--chunks-file`, `--model-name`,
`--model-revision`, `--device`, `--cache-dir`, `--qdrant-path`, `--allow-partial`,
and `--rebuild`. Input JSONL is fully validated before use, including all fields,
SHA-256 identities, duplicate IDs, blank lines, and accompanying report counts.
Failed ingestion requires explicit `--allow-partial`; a missing ingestion report
produces a warning. Use the generated Phase 2 report whenever available.

## Numerical validation and reports

Every embedding batch must have shape `(batch_count, detected_dimension)`, finite
float32 values, and nonzero L2-normalized rows. Wrong dimensions, NaN/Inf, or
invalid norms fail the build. The same checks guard query vectors.

`indexing_report.json` records status, counts, model identity/requested/resolved
revision, dimensions, effective token limit, device, package versions, distance,
logical/physical collection names, corpus fingerprint, batch size, durations,
errors, and warnings. Embedding duration measures encoding/validation; indexing
duration measures collection creation/upserts. Total duration also includes
model loading, token preflight, and verification, excluding final metadata/report
serialization. A reused index reports zero new embedding time.

## Dependencies and compatibility

uv installs CPU PyTorch wheels from the explicit official CPU index on Windows
and Linux, and uses PyPI for macOS. No torchvision, audio, training, or CUDA extras
are requested. Transformers is bounded to its tested 4.x line; Sentence
Transformers is bounded to 5.x. The lockfile records exact compatible versions,
including Pydantic 2.14.1 / Core 2.50.1 unchanged from earlier phases.

Consult the official [Sentence Transformers API](https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html),
[installation guidance](https://sbert.net/docs/installation.html), and
[uv CPU PyTorch configuration](https://docs.astral.sh/uv/guides/integration/pytorch/).
The latest documentation may describe newer major APIs than this locked baseline;
verification uses the actual installed versions and real local inference.

## Tests and opt-in real-model demonstration

```sh
uv run --locked python -m pytest
uv run --locked python scripts/semantic_smoke.py
uv run --locked python scripts/semantic_smoke.py --offline
```

The default tests use deterministic fake encoders, tokenizer/backend doubles,
and real temporary/in-memory Qdrant databases. They require no downloaded model,
network, GPU, or paid API. The separate smoke command ingests original fixtures,
uses actual MiniLM embeddings, checks repeated indexing, reopens the database,
and runs all five sample questions. It writes full actual output to
`data/processed/semantic_smoke_report.json`. These are functional smoke results,
not a retrieval benchmark. See [retrieval.md](retrieval.md) for actual rankings.

Baseline generation is implemented separately in Phase 3B; see
[generation.md](generation.md). Live Ollama verification requires local setup.
