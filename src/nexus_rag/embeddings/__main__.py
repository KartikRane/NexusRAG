"""Index processed chunks using local sentence embeddings and Qdrant."""

import argparse
import logging
from collections.abc import Sequence

from nexus_rag.embeddings.indexing import IndexingError, index_chunks
from nexus_rag.vector_cli import (
    add_vector_arguments,
    configure_utf8_output,
    operation_error,
    vector_settings,
)


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_output()
    parser = argparse.ArgumentParser(
        description="Build or reuse a verified dense index."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    command = subcommands.add_parser("index")
    add_vector_arguments(command)
    command.add_argument(
        "--rebuild",
        action="store_true",
        help="Create a fresh snapshot; retain old collections",
    )
    args = parser.parse_args(argv)
    settings = vector_settings(parser, args)
    logging.basicConfig(level=settings.log_level, format="%(levelname)s: %(message)s")
    try:
        report = index_chunks(
            settings,
            chunks_file=args.chunks_file,
            rebuild=args.rebuild,
            allow_partial=args.allow_partial,
        )
    except IndexingError as error:
        parser.exit(1, "Indexing failed: " + str(error) + "\n")
    except Exception as error:
        parser.exit(1, operation_error(error) + "\n")
    print(
        f"{report.status.upper()}: input={report.input_chunks} "
        f"indexed={report.indexed_chunks} collection={report.collection_name} "
        f"physical={report.physical_collection} "
        f"duration={report.total_duration_seconds:.3f}s"
    )
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
