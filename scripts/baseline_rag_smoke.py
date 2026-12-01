"""Opt-in real Ollama RAG smoke test; never downloads an LLM or substitutes a fake.

Run after manually installing Ollama and approving/pulling the configured model:
    uv run --locked python scripts/baseline_rag_smoke.py --offline
A missing runtime produces a blocked report with null answers and usage.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from pydantic import BaseModel, Field

from nexus_rag.config import Settings
from nexus_rag.embeddings.encoder import SentenceTransformerEncoder
from nexus_rag.embeddings.indexing import index_chunks
from nexus_rag.generation.pipeline import BaselineRAG, RAGExecutionError
from nexus_rag.ingestion.pipeline import ingest
from nexus_rag.json_io import write_json
from nexus_rag.retrieval.dense_retriever import DenseRetriever
from nexus_rag.vector_cli import configure_utf8_output

ROOT = Path(__file__).resolve().parents[1]


class SmokeReport(BaseModel):
    kind: str = "six-case functional smoke test, not a benchmark"
    verification: Literal["blocked", "completed", "failed"] = "blocked"
    llm_configuration: dict[str, Any]
    runtime: dict[str, Any] = Field(default_factory=dict)
    preflight_latency_seconds: float = 0.0
    message: str = ""
    cases: list[dict[str, Any]]
    manual_review: str = "Not performed: no real generated answers yet."


def check_ollama(settings: Settings) -> dict[str, Any]:
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(
            settings.ollama_base_url + "/api/tags",
            timeout=min(settings.llm_request_timeout, 5),
        ) as stream:
            payload = json.load(stream)
        models = payload["models"]
        expected = (
            settings.llm_model
            if ":" in settings.llm_model
            else settings.llm_model + ":latest"
        )
        matching = next(
            (
                model
                for model in models
                if model.get("name") == expected or model.get("model") == expected
            ),
            None,
        )
        if matching is None:
            return {
                "available": False,
                "error_code": "missing_model",
                "message": f"Local model {settings.llm_model} is missing. "
                f"After approval: ollama pull {settings.llm_model}",
                "model_digest": None,
            }
        runtime = {
            "available": True,
            "model_digest": matching.get("digest"),
            "reported_model": matching.get("name"),
        }
        try:
            with opener.open(
                settings.ollama_base_url + "/api/version", timeout=5
            ) as stream:
                runtime["ollama_version"] = json.load(stream).get("version")
        except (URLError, OSError, ValueError):
            runtime["ollama_version"] = None
        return runtime
    except (URLError, OSError, ValueError, KeyError, TypeError) as error:
        return {
            "available": False,
            "error_code": "ollama_unavailable",
            "message": f"Cannot reach Ollama at {settings.ollama_base_url} "
            f"({type(error).__name__}). Start/install it; no download attempted.",
            "model_digest": None,
        }


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument(
        "--offline", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    overrides: dict[str, Any] = {
        "raw_data_dir": ROOT / "tests" / "fixtures" / "documents",
        "embedding_offline": args.offline,
    }
    for key, value in (
        ("llm_model", args.model),
        ("ollama_base_url", args.base_url),
        ("processed_data_dir", args.processed_dir),
    ):
        if value is not None:
            overrides[key] = value
    settings = Settings(**overrides)
    cases = json.loads(
        (ROOT / "tests" / "fixtures" / "baseline_rag_cases.json").read_text(
            encoding="utf-8"
        )
    )
    report = SmokeReport(
        llm_configuration={
            name: getattr(settings, name)
            for name in (
                "llm_provider",
                "llm_model",
                "ollama_base_url",
                "llm_temperature",
                "llm_request_timeout",
                "llm_context_window",
                "llm_context_budget",
                "llm_max_output_tokens",
            )
        },
        cases=[
            {
                "case": case,
                "execution_status": "not_executed",
                "result": None,
                "failure": None,
                "answer": None,
                "citations": [],
                "usage": None,
                "retrieval_latency_seconds": None,
                "generation_latency_seconds": None,
                "total_latency_seconds": None,
            }
            for case in cases
        ],
    )
    path = settings.processed_data_dir / "baseline_rag_report.json"
    started = perf_counter()
    report.runtime = check_ollama(settings)
    report.preflight_latency_seconds = perf_counter() - started
    if not report.runtime["available"]:
        report.message = report.runtime["message"]
        write_json(path, report)
        print("BLOCKED: " + report.message)
        print("Saved blocked verification report:", path)
        return 2
    try:
        ingestion = ingest(settings)
        if ingestion.has_errors:
            raise RuntimeError("Sample ingestion failed")
        encoder = SentenceTransformerEncoder(settings)
        index_chunks(settings, encoder=encoder, rebuild=args.rebuild)
        with DenseRetriever(settings, encoder=encoder) as retriever:
            pipeline = BaselineRAG(settings, retriever=retriever)
            for entry in report.cases:
                question = entry["case"]["question"]
                try:
                    result = pipeline.ask(question)
                    entry.update(
                        execution_status="completed",
                        result=result.model_dump(mode="json"),
                        answer=result.answer,
                        citations=[c.model_dump(mode="json") for c in result.citations],
                        usage=result.usage.model_dump() if result.usage else None,
                        retrieval_latency_seconds=result.retrieval_latency_seconds,
                        generation_latency_seconds=result.generation_latency_seconds,
                        total_latency_seconds=result.total_latency_seconds,
                    )
                    print(question, "->", result.status, result.answer)
                except RAGExecutionError as error:
                    failure = error.failure
                    entry.update(
                        execution_status="operational_error",
                        failure=failure.model_dump(mode="json"),
                        answer=failure.model_response.answer
                        if failure.model_response
                        else None,
                        usage=failure.usage.model_dump() if failure.usage else None,
                        retrieval_latency_seconds=failure.retrieval_latency_seconds,
                        generation_latency_seconds=failure.generation_latency_seconds,
                        total_latency_seconds=failure.total_latency_seconds,
                    )
                    print(question, "-> ERROR:", error)
        failed = any(entry["execution_status"] != "completed" for entry in report.cases)
        report.verification = "failed" if failed else "completed"
        report.message = "Real execution recorded; manual review required."
        report.manual_review = (
            "Review answers: valid citations do not prove faithfulness."
        )
    except Exception as error:
        report.verification = "failed"
        report.message = f"Smoke setup failed ({type(error).__name__}): {error}"
    write_json(path, report)
    print("Saved real-model verification report:", path)
    return 0 if report.verification == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
