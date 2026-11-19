"""Typed application settings, loaded explicitly by application entry points."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
