"""Shared CLI options backed by the single application Settings model."""

import argparse
import io
import sys
from pathlib import Path

from pydantic import ValidationError
from pydantic_settings import SettingsError

from nexus_rag.config import Settings


def add_vector_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--chunks-file", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--model-revision")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--offline", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--qdrant-path", type=Path)
    parser.add_argument("--collection")
    parser.add_argument("--allow-partial", action="store_true")


def vector_settings(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> Settings:
    mapping = {
        "processed_dir": "processed_data_dir",
        "model_name": "embedding_model_name",
        "model_revision": "embedding_model_revision",
        "device": "embedding_device",
        "batch_size": "embedding_batch_size",
        "cache_dir": "model_cache_dir",
        "offline": "embedding_offline",
        "qdrant_path": "qdrant_path",
        "collection": "qdrant_collection_name",
        "top_k": "retrieval_top_k",
        "score_threshold": "retrieval_score_threshold",
        "llm_model": "llm_model",
        "ollama_base_url": "ollama_base_url",
        "llm_temperature": "llm_temperature",
        "llm_request_timeout": "llm_request_timeout",
        "llm_context_window": "llm_context_window",
        "llm_context_budget": "llm_context_budget",
        "llm_max_output_tokens": "llm_max_output_tokens",
    }
    overrides = {
        setting: getattr(args, argument)
        for argument, setting in mapping.items()
        if getattr(args, argument, None) is not None
    }
    try:
        return Settings(**overrides)
    except (ValidationError, SettingsError):
        parser.exit(
            2,
            "Invalid settings; check CLI values and NEXUS_RAG_ variables.\n",
        )


def operation_error(error: Exception) -> str:
    """Expose actionable validation errors without echoing parser input data."""
    if isinstance(error, ValidationError):
        return (
            "Invalid index metadata or stored chunk payload; inspect/rebuild the index"
        )
    if isinstance(error, ValueError):
        return str(error)
    return (
        f"{type(error).__name__}: operation failed; "
        "check local artifacts and permissions"
    )


def configure_utf8_output() -> None:
    """Use portable UTF-8 for redirected CLI text/JSON, including on Windows."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
