"""Integration tests use only local files and the installed package."""

import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pypdf import PdfWriter

from nexus_rag.config import Settings
from nexus_rag.ingestion.models import DocumentChunk, IngestionReport
from nexus_rag.ingestion.pipeline import ingest

FIXTURES = Path(__file__).parent / "fixtures" / "documents"


def settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        raw_data_dir=FIXTURES, processed_data_dir=tmp_path / "output", **overrides
    )


def read_chunks(output: Path) -> list[DocumentChunk]:
    return [
        DocumentChunk.model_validate_json(line)
        for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_end_to_end_and_repeat_without_duplicates(tmp_path: Path) -> None:
    configuration = settings(tmp_path, chunk_size=120, chunk_overlap=20)
    report = ingest(configuration)
    assert report.discovered_files == report.successful_files == 3
    assert report.failed_files == report.skipped_files == 0
    assert report.document_records == 4
    assert not report.issues
    chunks = read_chunks(configuration.processed_data_dir)
    assert report.total_chunks == len(chunks) > 4
    assert {chunk.file_type for chunk in chunks} == {"pdf", "md", "txt"}
    assert all(not Path(chunk.source).is_absolute() for chunk in chunks)
    assert [c.page_number for c in chunks if c.file_type == "pdf"] == sorted(
        c.page_number for c in chunks if c.file_type == "pdf"
    )
    assert report.total_chunk_characters == sum(len(c.content) for c in chunks)
    assert report.average_chunk_length == report.total_chunk_characters / len(chunks)
    exported = IngestionReport.model_validate_json(
        (configuration.processed_data_dir / "ingestion_report.json").read_text()
    )
    assert exported == report
    before = (configuration.processed_data_dir / "chunks.jsonl").read_bytes()
    repeated = ingest(configuration)
    after = (configuration.processed_data_dir / "chunks.jsonl").read_bytes()
    assert before == after
    assert repeated.total_chunks == report.total_chunks
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_partial_results_and_explicit_diagnostics(tmp_path: Path, caplog) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "good.txt").write_text("Original evidence", encoding="utf-8")
    (raw / "empty.txt").write_text("\n\t\x00", encoding="utf-8")
    (raw / "bad.pdf").write_bytes(b"malformed")
    (raw / "bad.txt").write_bytes(b"\xff")
    (raw / "image.png").write_bytes(b"unsupported")
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.write(raw / "scanned.pdf")
    with caplog.at_level(logging.INFO):
        report = ingest(Settings(raw_data_dir=raw, processed_data_dir=tmp_path / "out"))
    assert (
        report.discovered_files,
        report.successful_files,
        report.skipped_files,
        report.failed_files,
    ) == (6, 1, 3, 2)
    assert report.has_errors
    assert any("OCR" in issue.message for issue in report.issues)
    assert {issue.source for issue in report.issues} == {
        "empty.txt",
        "bad.pdf",
        "bad.txt",
        "image.png",
        "scanned.pdf",
    }
    assert report.document_records == report.total_chunks == 1
    assert "Original evidence" not in caplog.text
    assert str(tmp_path) not in report.model_dump_json()


def test_unreadable_file_does_not_abort_other_files(
    tmp_path: Path, monkeypatch
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "denied.txt").write_text("secret document body", encoding="utf-8")
    (raw / "good.txt").write_text("public", encoding="utf-8")
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        if path.name == "denied.txt":
            raise PermissionError("sensitive absolute path and document body")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    report = ingest(Settings(raw_data_dir=raw, processed_data_dir=tmp_path / "out"))
    assert report.successful_files == report.failed_files == 1
    assert "PermissionError" in report.issues[0].message
    assert "sensitive" not in report.model_dump_json()


def test_mixed_blank_and_text_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.append(FIXTURES / "agents.pdf")
    writer.write(raw / "mixed.pdf")
    report = ingest(Settings(raw_data_dir=raw, processed_data_dir=tmp_path / "out"))
    assert report.successful_files == 1
    assert report.document_records == 2
    assert report.issues[0].page_number == 1
    chunks = read_chunks(tmp_path / "out")
    assert [chunk.page_number for chunk in chunks] == [2, 3]


def test_discovery_order_empty_corpus_and_deleted_sources(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    shutil.copytree(FIXTURES, raw)
    configuration = Settings(raw_data_dir=raw, processed_data_dir=tmp_path / "out")
    ingest(configuration)
    sources = [chunk.source for chunk in read_chunks(tmp_path / "out")]
    assert sources == sorted(sources)
    for path in raw.rglob("*"):
        if path.is_file():
            path.unlink()
    report = ingest(configuration)
    assert report.discovered_files == report.total_chunks == 0
    assert (tmp_path / "out" / "chunks.jsonl").read_bytes() == b""


@pytest.mark.parametrize("layout", ["missing", "same", "output_inside", "input_inside"])
def test_invalid_directories_are_rejected_before_export(tmp_path: Path, layout) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    outputs = {
        "missing": tmp_path / "out",
        "same": raw,
        "output_inside": raw / "out",
        "input_inside": tmp_path,
    }
    source = tmp_path / "missing" if layout == "missing" else raw
    with pytest.raises(ValueError):
        ingest(Settings(raw_data_dir=source, processed_data_dir=outputs[layout]))


def test_export_failure_is_reported(tmp_path: Path) -> None:
    output_file = tmp_path / "not-a-directory"
    output_file.write_text("preserve", encoding="utf-8")
    report = ingest(Settings(raw_data_dir=FIXTURES, processed_data_dir=output_file))
    assert report.has_errors
    assert report.issues[-1].code == "export_error"
    assert output_file.read_text() == "preserve"


def run_cli(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "nexus_rag.ingestion", *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )


def test_cli_help_success_and_settings_defaults(tmp_path: Path, monkeypatch) -> None:
    assert run_cli("--help").returncode == 0
    monkeypatch.setenv("NEXUS_RAG_RAW_DATA_DIR", str(FIXTURES))
    monkeypatch.setenv("NEXUS_RAG_PROCESSED_DATA_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("NEXUS_RAG_CHUNK_SIZE", "120")
    monkeypatch.setenv("NEXUS_RAG_CHUNK_OVERLAP", "20")
    result = run_cli()
    assert result.returncode == 0, result.stderr
    assert "COMPLETE: discovered=3 successful=3" in result.stdout
    report = json.loads((tmp_path / "out" / "ingestion_report.json").read_text())
    assert report["chunk_size"] == 120
    assert report["chunk_overlap"] == 20
    override = run_cli("--chunk-size", "150", "--chunk-overlap", "30")
    assert override.returncode == 0
    assert (
        json.loads((tmp_path / "out" / "ingestion_report.json").read_text())[
            "chunk_size"
        ]
        == 150
    )


def test_cli_partial_failure_and_invalid_arguments(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "good.txt").write_text("evidence", encoding="utf-8")
    (raw / "broken.pdf").write_bytes(b"broken")
    result = run_cli("--input-dir", str(raw), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 1
    assert "PARTIAL/FAILED" in result.stdout
    assert "failed=1" in result.stdout
    assert "broken.pdf" in result.stderr
    invalid = run_cli("--chunk-size", "20", "--chunk-overlap", "20")
    assert invalid.returncode == 2
    assert "Invalid settings" in invalid.stderr
    missing = run_cli("--input-dir", str(tmp_path / "missing"))
    assert missing.returncode == 2


def test_discovery_failure_is_reported(tmp_path: Path, monkeypatch) -> None:
    import errno

    raw = tmp_path / "raw"
    raw.mkdir()

    def inaccessible_walk(root, *, onerror):
        onerror(PermissionError(errno.EACCES, "denied", str(root / "private")))
        return iter([])

    monkeypatch.setattr("nexus_rag.ingestion.pipeline.os.walk", inaccessible_walk)
    report = ingest(Settings(raw_data_dir=raw, processed_data_dir=tmp_path / "out"))
    assert report.has_errors
    assert report.issues[0].code == "discovery_error"
    assert report.issues[0].source == "private"
    assert report.discovered_files == 0


def test_failed_replacement_preserves_previous_chunks(
    tmp_path: Path, monkeypatch
) -> None:
    configuration = settings(tmp_path)
    ingest(configuration)
    before = (configuration.processed_data_dir / "chunks.jsonl").read_bytes()

    def denied(*arguments):
        raise PermissionError("replacement denied")

    monkeypatch.setattr("nexus_rag.ingestion.storage.os.replace", denied)
    report = ingest(configuration)
    assert report.has_errors
    assert report.issues[-1].code == "export_error"
    assert (configuration.processed_data_dir / "chunks.jsonl").read_bytes() == before


def test_nested_duplicate_filenames_and_unicode_provenance(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for folder in ("first", "second"):
        directory = raw / folder
        directory.mkdir(parents=True)
        (directory / "café.txt").write_text("same evidence", encoding="utf-8")
    report = ingest(Settings(raw_data_dir=raw, processed_data_dir=tmp_path / "out"))
    chunks = read_chunks(tmp_path / "out")
    assert report.successful_files == 2
    assert {chunk.source for chunk in chunks} == {"first/café.txt", "second/café.txt"}
    assert len({chunk.document_id for chunk in chunks}) == 2
    assert all(chunk.filename == "café.txt" for chunk in chunks)
