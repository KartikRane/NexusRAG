"""Typed application settings, loaded explicitly by application entry points."""

from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def validate_chunk_parameters(chunk_size: int, chunk_overlap: int) -> None:
    """Require integer sizes and a strictly positive forward step."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if type(chunk_overlap) is not int or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")


class Settings(BaseSettings):
    """Load defaults, optional .env values, and prefixed environment overrides.

    Relative data paths and .env are relative to the working directory. Creating
    settings does not create directories or initialize any external services.
    """

    model_config = SettingsConfigDict(
        env_prefix="NEXUS_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="NexusRAG", min_length=1)
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def validate_chunking(self) -> Self:
        validate_chunk_parameters(self.chunk_size, self.chunk_overlap)
        return self

    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", min_length=1
    )
    embedding_model_revision: str = Field(default="main", min_length=1)
    embedding_device: str = Field(
        default="cpu", pattern=r"^(cpu|mps|cuda(?::[0-9]+)?)$"
    )
    embedding_batch_size: int = Field(default=32, gt=0)
    model_cache_dir: Path = Path(".cache/nexus_rag/models")
    embedding_offline: bool = False
    qdrant_path: Path | None = None
    qdrant_collection_name: str = Field(
        default="nexusrag", pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
    )
    retrieval_top_k: int = Field(default=5, gt=0)
    retrieval_score_threshold: float | None = Field(
        default=None, ge=-1, le=1, allow_inf_nan=False
    )

    @property
    def local_qdrant_path(self) -> Path:
        return self.qdrant_path or self.processed_data_dir / "qdrant"

    llm_provider: Literal["ollama"] = "ollama"
    llm_model: str = Field(
        default="qwen2.5:1.5b-instruct", min_length=1, pattern=r"^\S+$"
    )
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = Field(default=0.0, ge=0, le=2, allow_inf_nan=False)
    llm_request_timeout: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    llm_context_window: int = Field(default=8192, gt=0)
    llm_context_budget: int = Field(default=3000, gt=0)
    llm_max_output_tokens: int = Field(default=512, gt=0)

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):
            raise ValueError("Ollama URL must be an HTTP(S) origin without credentials")
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError("Invalid Ollama port")
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_generation_budget(self) -> Self:
        if (
            self.llm_context_budget + self.llm_max_output_tokens
            > self.llm_context_window
        ):
            raise ValueError(
                "Context budget plus output reservation exceeds LLM window"
            )
        return self
