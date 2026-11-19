"""Run local ingestion with settings defaults and explicit command-line overrides."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from nexus_rag.config import Settings
from nexus_rag.ingestion.pipeline import ingest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest local PDF, Markdown, and TXT files."
    )
    parser.add_argument("--input-dir", type=Path, help="Input corpus directory")
    parser.add_argument("--output-dir", type=Path, help="Processed output directory")
    parser.add_argument(
        "--chunk-size", type=int, help="Maximum characters (uses settings default)"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, help="Overlap characters (uses settings default)"
    )
    arguments = parser.parse_args(argv)
    overrides = {
        setting: value
        for setting, value in {
            "raw_data_dir": arguments.input_dir,
            "processed_data_dir": arguments.output_dir,
            "chunk_size": arguments.chunk_size,
            "chunk_overlap": arguments.chunk_overlap,
        }.items()
        if value is not None
    }
    try:
        settings = Settings(**overrides)
    except ValidationError as error:
        # Do not echo input_value from dotenv/environment configuration.
        fields = ", ".join(
            ".".join(map(str, item["loc"])) or "chunk configuration"
            for item in error.errors()
        )
        parser.exit(
            2, f"Invalid settings: {fields}. Check chunk size/overlap and .env.\n"
        )
    logging.basicConfig(level=settings.log_level, format="%(levelname)s: %(message)s")
    try:
        report = ingest(settings)
    except (OSError, ValueError) as error:
        parser.exit(
            2,
            f"Cannot start ingestion ({type(error).__name__}); "
            "check directory existence, permissions, and overlap.\n",
        )
    status = "PARTIAL/FAILED" if report.has_errors else "COMPLETE"
    print(
        f"{status}: discovered={report.discovered_files} "
        f"successful={report.successful_files} skipped={report.skipped_files} "
        f"failed={report.failed_files} records={report.document_records} "
        f"chunks={report.total_chunks} characters={report.total_processed_characters} "
        f"average_chunk_length={report.average_chunk_length:.1f} "
        f"duration={report.duration_seconds:.3f}s "
        f"warnings={sum(issue.severity == 'warning' for issue in report.issues)} "
        f"errors={sum(issue.severity == 'error' for issue in report.issues)}"
    )
    return 1 if report.has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
