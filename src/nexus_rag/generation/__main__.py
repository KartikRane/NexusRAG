"""Ask a local baseline RAG pipeline; JSON output distinguishes failure/abstention."""

import argparse
import logging
from collections.abc import Sequence

from nexus_rag.generation.pipeline import BaselineRAG, RAGExecutionError
from nexus_rag.vector_cli import (
    add_vector_arguments,
    configure_utf8_output,
    vector_settings,
)


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_output()
    parser = argparse.ArgumentParser(
        description="Baseline local RAG with validated citations."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    add_vector_arguments(ask)
    ask.add_argument("--query", required=True)
    ask.add_argument("--top-k", type=int)
    ask.add_argument("--score-threshold", type=float)
    ask.add_argument("--model", "--llm-model", dest="llm_model")
    ask.add_argument("--base-url", dest="ollama_base_url")
    ask.add_argument("--temperature", type=float, dest="llm_temperature")
    ask.add_argument("--timeout", type=float, dest="llm_request_timeout")
    ask.add_argument("--context-window", type=int, dest="llm_context_window")
    ask.add_argument("--context-budget", type=int, dest="llm_context_budget")
    ask.add_argument("--max-output-tokens", type=int, dest="llm_max_output_tokens")
    ask.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    settings = vector_settings(parser, args)
    logging.basicConfig(level=settings.log_level, format="%(levelname)s: %(message)s")
    try:
        result = BaselineRAG(settings).ask(args.query)
    except RAGExecutionError as error:
        if args.json:
            print(error.failure.model_dump_json(indent=2))
        else:
            print(f"ERROR [{error.failure.stage}/{error.failure.error_code}]: {error}")
        return 1
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(
            f"Question: {result.question}\nStatus: {result.status}\n\n{result.answer}"
        )
        if not result.citations:
            print("\nCitations: none")
        for citation in result.citations:
            page = f" page={citation.page_number}" if citation.page_number else ""
            print(
                f"[{citation.evidence_id}] {citation.source}{page} "
                f"cosine={citation.similarity_score:.6f}\nchunk_id={citation.chunk_id}"
            )
        print(f"\nProvider: {result.provider}; configured model: {result.model}")
        print(
            f"Retrieval: {result.retrieval_latency_seconds:.3f}s; "
            f"generation: {result.generation_latency_seconds:.3f}s; "
            f"total: {result.total_latency_seconds:.3f}s"
        )
        if result.usage:
            print(f"Reported usage: {result.usage.model_dump_json()}")
        else:
            print("Token usage: unavailable (not estimated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
