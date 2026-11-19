"""Search a completed local index and display scored source chunks."""

import argparse
import json
import logging
from collections.abc import Sequence

from nexus_rag.retrieval.dense_retriever import DenseRetriever
from nexus_rag.vector_cli import (
    add_vector_arguments,
    configure_utf8_output,
    operation_error,
    vector_settings,
)


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_output()
    parser = argparse.ArgumentParser(description="Search a local dense cosine index.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("search")
    add_vector_arguments(command)
    command.add_argument("--query", required=True)
    command.add_argument("--top-k", type=int)
    command.add_argument("--score-threshold", type=float)
    command.add_argument("--source")
    command.add_argument("--file-type", choices=("pdf", "md", "txt"))
    command.add_argument("--page-number", type=int)
    command.add_argument(
        "--json", action="store_true", help="Emit full result records as JSON"
    )
    args = parser.parse_args(argv)
    settings = vector_settings(parser, args)
    logging.basicConfig(level=settings.log_level, format="%(levelname)s: %(message)s")
    try:
        with DenseRetriever(
            settings, chunks_file=args.chunks_file, allow_partial=args.allow_partial
        ) as retriever:
            results = retriever.search(
                args.query,
                source=args.source,
                file_type=args.file_type,
                page_number=args.page_number,
            )
    except Exception as error:
        parser.exit(1, "Search failed: " + operation_error(error) + "\n")
    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "results": [result.model_dump(mode="json") for result in results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"Query: {args.query}")
        if not results:
            print("No matching chunks.")
        for result in results:
            page = (
                f" page={result.chunk.page_number}" if result.chunk.page_number else ""
            )
            print(
                f"\n{result.rank}. cosine={result.score:.6f} "
                f"source={result.chunk.source}{page}\n"
                f"chunk_id={result.chunk.chunk_id}\n{result.chunk.content}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
