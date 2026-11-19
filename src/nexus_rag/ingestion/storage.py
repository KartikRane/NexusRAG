"""Stage complete UTF-8 outputs before replacing previous run artifacts."""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from nexus_rag.ingestion.models import DocumentChunk, IngestionReport


def write_outputs(
    output_dir: Path, chunks: Iterable[DocumentChunk], report: IngestionReport
) -> None:
    """Overwrite, never append; each replacement is atomic on one filesystem.

    Both files are staged before either replacement. The pair is not a database
    transaction: a failure during the second replacement can leave mixed runs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        for filename in ("chunks.jsonl", "ingestion_report.json"):
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=output_dir,
                prefix=".ingestion-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                staged.append((temporary, output_dir / filename))
                if filename == "chunks.jsonl":
                    for chunk in chunks:
                        stream.write(chunk.model_dump_json() + "\n")
                else:
                    stream.write(report.model_dump_json(indent=2) + "\n")
        for temporary, destination in staged:
            os.replace(temporary, destination)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
