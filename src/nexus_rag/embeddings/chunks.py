"""Strict input loading and order-independent corpus fingerprints."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from nexus_rag.ingestion.models import DocumentChunk, IngestionReport


@dataclass
class ChunkCorpus:
    chunks: list[DocumentChunk]
    fingerprint: str
    warnings: list[str]


def corpus_fingerprint(chunks: list[DocumentChunk]) -> str:
    payload = [
        chunk.model_dump(mode="json")
        for chunk in sorted(chunks, key=lambda chunk: chunk.chunk_id)
    ]
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_chunks(path: Path, *, allow_partial: bool = False) -> ChunkCorpus:
    """Validate the entire input before inference or index mutation."""
    chunks: list[DocumentChunk] = []
    identifiers: set[str] = set()
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    raw = json.loads(line)
                    if (
                        not isinstance(raw, dict)
                        or not set(DocumentChunk.model_fields) <= raw.keys()
                    ):
                        raise ValueError("Missing chunk fields")
                    chunk = DocumentChunk.model_validate_json(line, strict=True)
                    if any(
                        not re.fullmatch(r"[0-9a-f]{64}", identifier)
                        for identifier in (chunk.chunk_id, chunk.document_id)
                    ):
                        raise ValueError("Expected SHA-256 identifiers")
                except ValueError as error:
                    raise ValueError(
                        f"Invalid chunk JSONL record at line {number}"
                    ) from error
                if chunk.chunk_id in identifiers:
                    raise ValueError(
                        f"Duplicate chunk identifier at line {number}: {chunk.chunk_id}"
                    )
                identifiers.add(chunk.chunk_id)
                chunks.append(chunk)
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Cannot read chunk JSONL ({type(error).__name__})") from error
    if not chunks:
        raise ValueError("Chunk JSONL is empty; run ingestion before indexing")
    warnings: list[str] = []
    report_path = path.with_name("ingestion_report.json")
    if report_path.exists():
        try:
            report = IngestionReport.model_validate_json(
                report_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            raise ValueError(
                "Cannot validate the accompanying ingestion report"
            ) from error
        if report.total_chunks != len(chunks):
            raise ValueError("Ingestion report chunk count does not match JSONL")
        if (
            report.discovered_files
            != report.successful_files + report.skipped_files + report.failed_files
        ):
            raise ValueError("Ingestion report file counts are inconsistent")
        if report.has_errors or report.failed_files:
            if not allow_partial:
                raise ValueError(
                    "Ingestion failed; fix it or explicitly use --allow-partial"
                )
            warnings.append(
                "Partial ingestion explicitly accepted; some sources may be missing."
            )
        warnings.extend(
            f"Ingestion warning: {issue.code}"
            for issue in report.issues
            if issue.severity == "warning"
        )
    else:
        warnings.append(
            "No ingestion report found; only JSONL integrity was validated."
        )
    return ChunkCorpus(chunks, corpus_fingerprint(chunks), warnings)
