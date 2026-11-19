"""Deterministic local discovery and explicit per-file ingestion outcomes."""

import logging
import os
from pathlib import Path
from time import perf_counter

from nexus_rag.config import Settings
from nexus_rag.ingestion.chunking import chunk_document
from nexus_rag.ingestion.loaders import LOADERS, load_document
from nexus_rag.ingestion.models import DocumentChunk, IngestionReport, ProcessingIssue
from nexus_rag.ingestion.normalization import normalize_text
from nexus_rag.ingestion.storage import write_outputs

logger = logging.getLogger(__name__)


def _record(report: IngestionReport, issue: ProcessingIssue) -> None:
    report.issues.append(issue)
    level = logging.ERROR if issue.severity == "error" else logging.WARNING
    logger.log(
        level, "%s [%s]: %s", issue.source or "corpus", issue.code, issue.message
    )


def discover_files(root: Path, report: IngestionReport) -> list[Path]:
    """List candidates deterministically, without following directory symlinks."""
    files: list[Path] = []

    def on_error(error: OSError) -> None:
        source = None
        if error.filename:
            try:
                source = Path(error.filename).relative_to(root).as_posix()
            except ValueError:
                pass
        _record(
            report,
            ProcessingIssue(
                severity="error",
                code="discovery_error",
                source=source,
                message=f"Cannot enumerate directory ({type(error).__name__}).",
            ),
        )

    for current, directories, filenames in os.walk(root, onerror=on_error):
        for name in sorted(directories):
            path = Path(current) / name
            if path.is_symlink() or path.is_junction():
                _record(
                    report,
                    ProcessingIssue(
                        severity="warning",
                        code="symlink_directory",
                        source=path.relative_to(root).as_posix(),
                        message="Symlink or junction directory was not traversed.",
                    ),
                )
        directories[:] = sorted(
            name
            for name in directories
            if not (
                (Path(current) / name).is_symlink()
                or (Path(current) / name).is_junction()
            )
        )
        files.extend(Path(current) / name for name in filenames if name != ".gitkeep")
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def ingest(settings: Settings) -> IngestionReport:
    """Process local files and export partial successes with explicit diagnostics.

    Invalid directory layouts raise ValueError before touching outputs. Load
    failures are isolated per file; discovery/export errors are report issues.
    """
    started = perf_counter()
    root = settings.raw_data_dir.resolve()
    output = settings.processed_data_dir.resolve()
    if not root.is_dir():
        raise ValueError("Input directory must exist and be a directory")
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Input and output directories must not overlap")
    report = IngestionReport(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks: list[DocumentChunk] = []
    files = discover_files(root, report)
    report.discovered_files = len(files)
    for path in files:
        source = path.relative_to(root).as_posix()
        if path.is_symlink() or path.suffix.lower() not in LOADERS:
            report.skipped_files += 1
            _record(
                report,
                ProcessingIssue(
                    severity="warning",
                    code="unsupported_or_symlink",
                    source=source,
                    message="Unsupported format or symbolic-link file; skipped.",
                ),
            )
            continue
        try:
            documents = load_document(path, source=source)
            file_chunks: list[DocumentChunk] = []
            record_count = character_count = 0
            file_issues: list[ProcessingIssue] = []
            for document in documents:
                normalized = normalize_text(document.content)
                if not normalized.strip():
                    file_issues.append(
                        ProcessingIssue(
                            severity="warning",
                            code="no_extractable_text"
                            if document.file_type == "pdf"
                            else "empty_document",
                            source=source,
                            page_number=document.page_number,
                            message=(
                                "No extractable PDF text; OCR is not supported."
                                if document.file_type == "pdf"
                                else "Document has no non-whitespace text."
                            ),
                        )
                    )
                    continue
                document = document.model_copy(update={"content": normalized})
                file_chunks.extend(
                    chunk_document(
                        document,
                        chunk_size=settings.chunk_size,
                        chunk_overlap=settings.chunk_overlap,
                    )
                )
                record_count += 1
                character_count += len(normalized)
            if not documents:
                file_issues.append(
                    ProcessingIssue(
                        severity="warning",
                        code="empty_document",
                        source=source,
                        message="PDF contains no pages; OCR is not supported.",
                    )
                )
        except Exception as error:
            # File boundary: third-party parsing failures must not abort the run.
            # Exception messages can contain document bytes or absolute paths.
            report.failed_files += 1
            _record(
                report,
                ProcessingIssue(
                    severity="error",
                    code="load_error",
                    source=source,
                    message=f"Could not load/process file ({type(error).__name__}).",
                ),
            )
            continue
        for issue in file_issues:
            _record(report, issue)
        if not file_chunks:
            report.skipped_files += 1
            continue
        chunks.extend(file_chunks)
        report.successful_files += 1
        report.document_records += record_count
        report.total_processed_characters += character_count
        logger.info(
            "Processed %s: %d records, %d chunks",
            source,
            record_count,
            len(file_chunks),
        )
    report.total_chunks = len(chunks)
    report.total_chunk_characters = sum(chunk.character_count for chunk in chunks)
    report.average_chunk_length = (
        report.total_chunk_characters / report.total_chunks if chunks else 0.0
    )
    report.duration_seconds = perf_counter() - started
    try:
        write_outputs(output, chunks, report)
    except OSError as error:
        _record(
            report,
            ProcessingIssue(
                severity="error",
                code="export_error",
                message=f"Could not export outputs ({type(error).__name__}).",
            ),
        )
    return report
