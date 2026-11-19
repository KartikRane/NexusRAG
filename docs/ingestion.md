# Local document ingestion

## Run it

From the repository root after `uv sync --locked`:

```sh
uv run --locked python -m nexus_rag.ingestion --help
uv run --locked python -m nexus_rag.ingestion --input-dir tests/fixtures/documents --output-dir data/processed
```

Use `--chunk-size 240 --chunk-overlap 40` to exercise smaller overlapping windows.
Without arguments the pipeline uses `Settings`: input `data/raw`, output
`data/processed`, size `1000`, overlap `200`. CLI constructor overrides precede
process environment variables, then `.env`, then defaults. There is no second
configuration file or independent CLI-only settings mechanism.

Programmatic usage:

```python
from pathlib import Path
from nexus_rag.config import Settings
from nexus_rag.ingestion.pipeline import ingest

report = ingest(
    Settings(
        raw_data_dir=Path("tests/fixtures/documents"),
        processed_data_dir=Path("data/processed"),
    )
)
if report.has_errors:
    print("Partial/failed ingestion; inspect report.issues")
```

## Processing stages

1. Validate the input directory and reject overlapping input/output directory
   trees before creating outputs. This prevents reingesting generated files or
   overwriting source files.
2. Walk nested directories without following symlinks/junctions, then sort by
   corpus-relative POSIX path. `.gitkeep` is ignored. Other unsupported files
   count as discovered/skipped and generate warnings.
3. Dispatch by case-insensitive extension. `.txt` and `.md` use strict UTF-8 with
   optional BOM removal. `.pdf` uses pypdf in strict mode, emitting one document
   per page. Encrypted PDFs are explicitly unsupported, including empty-password
   encrypted files. Loading all pages completes before accepting that file.
4. Normalize each record conservatively. Empty text/page records generate
   warnings and are omitted. PDF pages without text explicitly mention that OCR
   is unsupported; blank pages and scanned pages cannot be reliably distinguished.
5. Generate character windows and enrich chunk metadata without changing the
   document's source. Each file is accepted as a unit; a processing exception
   discards its pending records/chunks and marks the file failed.
6. Export successful chunks and the structured report, including any partial
   failures. No paid API, external service, embedding model, or LLM is used.

## Data models

`Document` is a loaded file record for TXT/Markdown or one extracted PDF page.
The pipeline supplies normalized content to chunking. Document records themselves
are not exported separately in this phase.

| Field | Meaning |
| --- | --- |
| `document_id` | Full SHA-256 of a versioned JSON tuple: source plus original file SHA-256 |
| `source` | Normalized, corpus-relative POSIX file path, e.g. `nested/embeddings.txt` |
| `filename` | Source basename, including extension |
| `file_type` | `pdf`, `md`, or `txt` |
| `content` | Loaded text; replaced with normalized text before chunking |
| `page_number` | One-based physical PDF page index; `null` for Markdown/TXT |
| `metadata` | JSON-compatible values; loader adds `file_sha256` and `page_count` |

All PDF page records from one file share `document_id`; `(document_id,
page_number)` identifies the page. TXT/Markdown have `page_count=1` as a single
text record; this is not an inferred printed page count.

`DocumentChunk` carries source fields and adds:

| Field | Meaning |
| --- | --- |
| `chunk_id` | SHA-256 of version tag, document ID, page, normalized hash, chunk settings, index, start, end |
| `chunk_index` | Zero-based emitted chunk index within the file record/PDF page; resets per page |
| `character_count` | `len(content)` in Python Unicode code points |
| `start_offset` | Zero-based inclusive position in the normalized record |
| `end_offset` | Exclusive position in the same normalized record |

For every exported chunk, `content == normalized_text[start_offset:end_offset]`
and `character_count == end_offset - start_offset`. These offsets are not UTF-8
byte positions, raw-file positions, grapheme clusters, or PDF coordinates. Models
validate count/offset consistency and reject blank chunks or nonportable sources.

Metadata is copied independently to preserve caller-supplied JSON-compatible
metadata without aliasing. Chunks add `normalized_sha256`, `normalization`
(`conservative-v1`), `chunking` (`character-v1`), `chunk_size`, and `chunk_overlap`.
The pipeline does not copy arbitrary PDF author/title metadata, which could
contain private or machine-specific values.

Moving a corpus root while retaining relative paths and bytes preserves IDs.
Renaming a source or changing its original bytes changes the file ID, including
changes to PDF metadata. Chunk settings and normalized content affect chunk IDs.
There are no timestamps, process-specific hashes, absolute paths, or random IDs
in exported chunk records. Algorithm changes must revise their identity tags.

## Conservative normalization

Normalization converts CRLF and CR to LF, removes null characters, makes
whitespace-only lines empty, and removes outer blank lines. It retains internal
paragraph boundaries, Markdown headings/fences, indentation (including the first
line), tabs on nonblank lines, Unicode, case, mathematics, and trailing Markdown
hard-break spaces. It deliberately avoids a blanket `strip()` that would destroy
first-line code indentation. No stemming, lowercasing, stop-word filtering, Unicode
normalization, paragraph reflow, or dehyphenation is performed. Whitespace-only
lines inside code fences lose their spaces, but code-line indentation survives.

## Character chunking algorithm

Validate integer `chunk_size > 0` and `0 <= chunk_overlap < chunk_size`. The
same validation helper backs settings and standalone chunking.

At each start offset:

1. Set the hard end to `min(start + chunk_size, len(text))`.
2. If this reaches the record end, emit the remaining text without splitting.
3. Otherwise search the later part of the window for a paragraph separator,
   then a line break, then whitespace. Prefer the last boundary of the first
   available category. Search begins at
   `start + max(chunk_size // 2, chunk_overlap + 1)`, avoiding tiny chunks and
   ensuring forward progress. Include the separator in the preceding slice.
4. Fall back to the hard end when no natural boundary fits.
5. Emit the exact slice without trimming if it contains substantive text.
6. Stop at the record end; otherwise set `next_start = end - chunk_overlap`.

Natural boundaries change ends, not overlap: adjacent windows overlap by exactly
the configured number of code points. Whitespace-only windows are omitted, so
emitted chunks separated by blank windows may have less overlap. Every substantive
character is covered. Very long paragraphs and tokens use hard boundaries;
Unicode code points remain intact, but combining sequences can be split. Every
nonfinal step advances at least one character, including overlap `size - 1`.

This is character-based, not token-aware or semantic. Code fences and equations
can cross chunk boundaries; their formatting is preserved within each slice.

## Storage, statistics, and errors

`chunks.jsonl` is UTF-8, one full serialized chunk per line. `ingestion_report.json`
is a JSON object. Both are staged in temporary files in the output directory
before replacement. Each replacement is atomic on that filesystem, and repeated
runs overwrite rather than append. Chunks from removed files disappear on rerun.

The pair is not a transaction. If the second replacement fails, outputs can
represent different runs. Any export error returns a failed report and a CLI
failure; do not consume outputs after a failed export. The returned/logged report
contains export errors even when filesystem permissions prevent saving them.
There is no concurrent-writer lock or resumable index in this phase.

| Report field | Definition |
| --- | --- |
| `discovered_files` | All candidate file entries except `.gitkeep`, including unsupported types |
| `successful_files` | Files producing at least one chunk |
| `skipped_files` | Unsupported/symlink files or files with no usable text |
| `failed_files` | Files failing loading/normalization/chunking |
| `document_records` | Nonempty normalized file/page records from successful files |
| `total_chunks` | Number of exported chunk records |
| `total_processed_characters` | Sum of normalized record lengths, counting each page once |
| `total_chunk_characters` | Sum of chunk lengths, including duplicated overlap |
| `average_chunk_length` | Total chunk characters divided by chunk count, or zero |
| `duration_seconds` | Discovery/processing duration measured by monotonic clock, excluding output serialization |
| `chunk_size`, `chunk_overlap` | Effective run configuration |
| `issues` | Severity, code, relative source, optional page, and safe diagnostic |

File outcomes partition discovered files. Discovery errors refer to directories
and export errors refer to outputs; neither increases `failed_files`, but both
make `report.has_errors` true. A partially textual PDF is successful with warnings
for omitted blank pages. Reports vary in duration; chunk JSONL is byte-stable for
unchanged inputs, settings, and dependency/algorithm versions.

CLI exit codes: `0` complete, with warnings allowed; `1` processing/discovery/export
errors, possibly partial results; `2` invalid arguments, settings, or directory
layout. Logs contain source names, counts, and exception class names, not full
document contents or raw parser exception messages. pypdf may additionally emit
its own parser diagnostics. Inspect damaged PDFs rather than treating partial
text as proof of complete extraction.

## Samples and offline tests

`tests/fixtures/documents` contains three original, nonconfidential source files:

- `rag.md`: RAG, provenance, an indented Python code fence, and MCP tool boundaries.
- `nested/embeddings.txt`: vector embeddings, accented text, Greek, Japanese,
  and mathematical Unicode.
- `agents.pdf`: two deterministic, extractable pages on agents and bounded
  corrective workflows. It was authored using ReportLab with invariant output;
  ReportLab is not a project dependency and is not needed to run tests.

Tests cover real extraction, malformed/encrypted/blank PDFs, page provenance,
UTF-8/BOM, normalization, code indentation, invalid settings, coverage, exact
overlap, extreme overlap progress, deterministic IDs, portable nested sources,
JSON round trips, repeated ingestion, partial results, discovery/export failures,
and CLI execution. Fixtures are tracked separately from ignored generated data.

## Deferred work

No OCR, web/remote ingestion, alternate text encodings, semantic splitting,
answer generation, agent graph,
or benchmark evaluation is implemented. Large or hostile documents need future
resource limits and isolation. Processing currently loads files and generated
chunks into memory. Embedding generation and dense retrieval are implemented in Phase 3A; see
[embeddings.md](embeddings.md) and [retrieval.md](retrieval.md). The real-world corpus
will be selected separately.
