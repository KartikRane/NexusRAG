"""Typed application settings, loaded explicitly by application entry points."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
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
