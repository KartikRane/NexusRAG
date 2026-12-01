# Persistent local semantic retrieval

## Index and query paths

```mermaid
flowchart LR
    A[chunks.jsonl + ingestion report] --> B[Validate records and token lengths]
    B --> C[Shared sentence encoder]
    C --> D[Validated unit vectors]
    D --> E[Fresh Qdrant snapshot + full payloads]
    E --> F[Verify exact point set]
    F --> G[Publish ready manifest]
    Q[Query + optional filters] --> V[Validate query and current index identity]
    G --> V
    V --> QE[Same encoder and normalization]
    QE --> S[Cosine search]
    E --> S
    S --> R[Rank + score + original DocumentChunk]
```

`DenseRetriever` returns typed `RetrievedChunk` records containing rank, cosine
score, and the original Phase 2 `DocumentChunk`. Retrieval selects evidence; it
does not determine whether that evidence answers the question.

## Qdrant collections and payloads

The adapter uses Qdrant Client's persistent local mode, without Docker, a server,
or cloud inference. The default directory is `<processed_data_dir>/qdrant`.
`QDRANT_PATH` can override it; keep custom locations outside tracked source.
The logical collection defaults to `nexusrag`. Physical snapshots use a unique
suffix and one unnamed vector with dynamically detected size and Cosine distance.
For the baseline, the collection dimension is 384.

Point IDs are UUIDv5 using the standard URL namespace and the stable string
`nexus-rag:chunk:<original chunk_id>`. Upserting the same chunk therefore replaces
its point. The payload is the complete JSON representation of `DocumentChunk`:
original chunk/document IDs, source, filename, file type, page, chunk index,
content, character count, offsets, and metadata. No provenance schema is duplicated.

Existing collection vector dimensions and distance are validated before use.
Counts use Qdrant's exact count operation; successful builds and reused indexes
also verify the complete expected UUID set. Context managers close local clients
and release the database lock. Persistent local mode is intended for a single
client/process at a time, not shared multi-worker serving.

See the official [Qdrant client local-mode examples](https://github.com/qdrant/qdrant-client)
and [Qdrant documentation](https://qdrant.tech/documentation/).

## Identity and lifecycle

Corpus fingerprints hash all canonical chunk payloads sorted by chunk ID. They
are order-independent and detect changes even if a record keeps the same ID.
Encoding fingerprints additionally include the actual/requested model revision,
model name, dimension, token limit, normalization, symmetric prompt configuration,
device, relevant package versions, schema version, and distance. Cache paths and
batch size are excluded because they are operational settings.

The authoritative manifest is stored at
`<qdrant_path>/.nexusrag/<logical_collection>.json`, replaced atomically while the
local Qdrant client owns its exclusive database lock.

1. Validate the entire corpus and tokenizer lengths before writing a build.
2. If a ready manifest matches the corpus/encoder and exact point set, reuse it
   without recomputing document vectors.
3. If corpus/configuration changed or a previous build is incomplete, reject by
   default and request `--rebuild` or a different `--collection`.
4. Explicit rebuilding writes a `building` manifest for a new physical collection.
   Previous collections are retained, never silently deleted.
5. Embed/upsert batches, validate numerical values, and verify exact final count
   and point IDs before publishing `ready`. Publish the success report afterward.
6. Exceptions mark the build `failed` and write a failed report where possible.
   If interrupted, the `building` marker remains. Search rejects both states.
   Recover by explicitly rebuilding; partial physical collections remain inactive.

A manifest, not an old report or a raw Qdrant collection's existence, determines
searchability. Filesystem failures can prevent saving failure diagnostics; the
CLI still fails. No distributed transaction, garbage collector, or multi-writer
coordination is implemented. Old snapshots consume disk until deliberately
managed in a later phase.

Search revalidates current processed input against the manifest and compares the
active encoder identity. Changed/deleted document chunks require reindexing;
stale results are rejected rather than silently returned. Returned payloads must
also match the current corpus. This consistency check rereads JSONL on every
query, which favors correctness and simplicity over large-corpus throughput.

## Commands and filtering

After ingestion:

```sh
uv run --locked python -m nexus_rag.embeddings index
uv run --locked python -m nexus_rag.retrieval search --query "What is retrieval-augmented generation?" --top-k 3
uv run --locked python -m nexus_rag.retrieval search --query "How do agents work?" --file-type pdf --page-number 1 --json
uv run --locked python -m nexus_rag.retrieval search --query "What are embeddings?" --source nested/embeddings.txt
uv run --locked python -m nexus_rag.embeddings index --rebuild
```

All commands work with PowerShell or a Linux shell as written. If uv is outside
PATH in this Windows environment, substitute
`& "$env:LOCALAPPDATA\NexusRAG\tools\bin\uv.exe"` for `uv`.

Defaults: top-K 5, no score threshold. Options include `--top-k`,
`--score-threshold`, `--source`, `--file-type`, `--page-number`, and `--json`.
Metadata conditions are combined with AND. Sources use relative POSIX paths,
file types are `pdf`, `md`, or `txt`, and PDF page numbers start at one.
Top-K must be positive and thresholds finite within `[-1, 1]`.

New settings use the existing `NEXUS_RAG_` prefix:

| Suffix | Default |
| --- | --- |
| `QDRANT_PATH` | `<processed_data_dir>/qdrant` |
| `QDRANT_COLLECTION_NAME` | `nexusrag` |
| `RETRIEVAL_TOP_K` | `5` |
| `RETRIEVAL_SCORE_THRESHOLD` | unset |

Search displays the query, rank, score, source, optional page, chunk ID, and text.
CLI text and JSON use UTF-8, including redirected Windows output. JSON preserves full result records. No matches produce an empty list and
a successful exit. Operations fail with exit 1; invalid CLI/settings use exit 2.
Use `--offline` after caching the model. Both CLIs share the same settings and
model/cache/database overrides; `--allow-partial` is required when accepting a
failed ingestion report. Indexing reports warnings about missing ingestion reports.

## Actual real-model smoke results

Observed on 2026-11-19 using four chunks from the existing synthetic corpus,
MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU, and no score
threshold. Scores below are rounded; the ignored smoke report stores full values,
text, IDs, metadata, norms, configuration, and durations.

| Query | Rank 1 | Rank 2 | Rank 3 |
| --- | --- | --- | --- |
| What is retrieval-augmented generation? | agents.pdf p2: 0.419994 | rag.md: 0.314992 | embeddings.txt: 0.214586 |
| How do vector embeddings work? | embeddings.txt: 0.549564 | rag.md: 0.069377 | agents.pdf p1: 0.006095 |
| What is the role of an AI agent? | agents.pdf p1: 0.657291 | embeddings.txt: 0.135168 | rag.md: 0.134403 |
| What is the Model Context Protocol? | rag.md: 0.417686 | agents.pdf p1: 0.313245 | agents.pdf p2: 0.161481 |
| How does photosynthesis work? | agents.pdf p2: 0.054591 | agents.pdf p1: 0.038542 | rag.md: 0.017197 |

`embeddings.txt` refers to `nested/embeddings.txt`. The RAG question ranks a
retrieval-workflow page above the RAG document: cosine ranking is imperfect, and
the mixed-topic Markdown chunk can dilute a specific concept. This explanation
is a plausible interpretation, not an experimentally isolated cause.

The photosynthesis question has no answer in the corpus. Without a cutoff,
nearest-neighbor search still returns the closest available vectors. Its low
scores here do not establish a calibrated out-of-domain detection rule. Scores
are similarities, not confidence probabilities; any threshold needs evaluation
on a representative dataset. No answer correctness or retrieval accuracy metric
is claimed from these five examples.

## Limitations and next work

This is exact local dense cosine retrieval over a small corpus. It has no keyword
search, hybrid fusion, cross-encoder reranking, query rewriting, LLM generation,
agents, or formal relevance evaluation. CPU inference, full-corpus preflight,
in-memory input lists, full point-set checks, and per-query corpus revalidation
are deliberate baseline trade-offs. Future work can evaluate token-aware chunking,
more suitable embedding models, relevance datasets, and index maintenance before
adding later retrieval strategies.

Baseline generation is implemented separately in Phase 3B; see
[generation.md](generation.md). Live Ollama verification requires local setup.
