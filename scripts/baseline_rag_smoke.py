"""Opt-in real Ollama RAG smoke test; never downloads an LLM or substitutes a fake.

Run after manually installing Ollama and approving/pulling the configured model:
    uv run --locked python scripts/baseline_rag_smoke.py --offline
A missing runtime produces a blocked report with null answers and usage.
"""

import argparse
import json
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Literal
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from pydantic import BaseModel, Field

from nexus_rag.config import Settings
from nexus_rag.embeddings.chunks import read_chunks
from nexus_rag.embeddings.encoder import SentenceTransformerEncoder
from nexus_rag.embeddings.indexing import index_chunks
from nexus_rag.generation.pipeline import BaselineRAG, RAGExecutionError
from nexus_rag.generation.prompts import PROMPT_VERSION
from nexus_rag.ingestion.pipeline import ingest
from nexus_rag.json_io import write_json
from nexus_rag.retrieval.dense_retriever import DenseRetriever
from nexus_rag.retrieval.models import IndexManifest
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
    reproducibility: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    timing_statistics: dict[str, Any] = Field(default_factory=dict)


def capture_reproducibility(settings: Settings) -> dict[str, Any]:
    """Read configuration/artifacts without loading models or opening Qdrant.

    Saved manifest information is explicitly historical, not a fresh validation
    of the embedding model, database, or runtime compatibility.
    """
    metadata: dict[str, Any] = {
        "prompt_version": PROMPT_VERSION,
        "retrieval_configuration": {
            "top_k": settings.retrieval_top_k,
            "score_threshold": settings.retrieval_score_threshold,
            "collection": settings.qdrant_collection_name,
            "distance": "Cosine",
        },
        "embedding_configuration": {
            "model_name": settings.embedding_model_name,
            "requested_revision": settings.embedding_model_revision,
            "device": settings.embedding_device,
            "offline": settings.embedding_offline,
        },
        "corpus_fingerprint": None,
        "saved_index_metadata": None,
        "active_index_verification": "not_performed",
        "package_versions": {
            name: version(name)
            for name in (
                "nexus-rag",
                "langchain-core",
                "langchain-ollama",
                "ollama",
                "sentence-transformers",
                "qdrant-client",
                "pydantic",
                "pydantic-core",
            )
        },
        "artifact_warnings": [],
    }
    try:
        corpus = read_chunks(settings.processed_data_dir / "chunks.jsonl")
        metadata["corpus_fingerprint"] = corpus.fingerprint
    except (OSError, ValueError):
        metadata["artifact_warnings"].append(
            "Processed corpus unavailable/invalid; fingerprint not recorded."
        )
    manifest_path = (
        settings.local_qdrant_path
        / ".nexusrag"
        / f"{settings.qdrant_collection_name}.json"
    )
    if manifest_path.exists():
        try:
            manifest = IndexManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
            metadata["saved_index_metadata"] = {
                "observation": "saved_manifest_only; not reverified this run",
                "manifest": manifest.model_dump(mode="json"),
            }
        except (OSError, ValueError):
            metadata["artifact_warnings"].append(
                "Saved index manifest unavailable/invalid."
            )
    return metadata


def write_report(path: Path, report: SmokeReport) -> None:
    """Aggregate measured attempts only; unavailable measurements remain null."""
    executed = [
        case for case in report.cases if case["execution_status"] != "not_executed"
    ]
    attempted = [
        case
        for case in executed
        if (case.get("result") or case.get("failure") or {}).get("generation_attempted")
    ]
    generation_times = [
        case["generation_latency_seconds"]
        for case in attempted
        if case["generation_latency_seconds"] is not None
    ]
    total_times = [
        case["total_latency_seconds"]
        for case in executed
        if case["total_latency_seconds"] is not None
    ]
    report.timing_statistics = {
        "executed_cases": len(executed),
        "generation_attempts": len(attempted),
        "mean_generation_latency_seconds": mean(generation_times)
        if generation_times
        else None,
        "mean_total_latency_seconds": mean(total_times) if total_times else None,
        "timings_are_not_a_benchmark": True,
    }
    write_json(path, report)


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
                "citation_check": "not_evaluated",
                "grounding_review": "not_performed",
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
    report.reproducibility = capture_reproducibility(settings)
    path = settings.processed_data_dir / "baseline_rag_report.json"
    started = perf_counter()
    report.runtime = check_ollama(settings)
    report.preflight_latency_seconds = perf_counter() - started
    if not report.runtime["available"]:
        report.message = report.runtime["message"]
        report.errors.append(report.runtime["error_code"])
        write_report(path, report)
        print("BLOCKED: " + report.message)
        print("Saved blocked verification report:", path)
        return 2
    try:
        ingestion = ingest(settings)
        if ingestion.has_errors:
            raise RuntimeError("Sample ingestion failed")
        encoder = SentenceTransformerEncoder(settings)
        indexing = index_chunks(settings, encoder=encoder, rebuild=args.rebuild)
        report.reproducibility = capture_reproducibility(settings)
        report.reproducibility["active_index_verification"] = indexing.status
        report.reproducibility["active_embedding"] = encoder.spec.model_dump(
            mode="json"
        )
        with DenseRetriever(settings, encoder=encoder) as retriever:
            pipeline = BaselineRAG(settings, retriever=retriever)
            for entry in report.cases:
                question = entry["case"]["question"]
                try:
                    result = pipeline.ask(question)
                    entry.update(
                        execution_status="completed",
                        citation_check="passed_identifier_integrity_only",
                        grounding_review="pending_manual_review",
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
                    report.errors.append(
                        entry["case"]["id"] + ": " + failure.error_code
                    )
                    entry.update(
                        execution_status="operational_error",
                        citation_check="failed"
                        if failure.error_code == "citation_error"
                        else "not_evaluated",
                        grounding_review="pending_manual_review"
                        if failure.model_response
                        else "not_performed",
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
        report.errors.append(type(error).__name__)
    write_report(path, report)
    print("Saved real-model verification report:", path)
    return 0 if report.verification == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
