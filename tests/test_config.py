"""Verify settings defaults, override precedence, and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from nexus_rag.config import Settings


def test_default_settings() -> None:
    settings = Settings()

    assert settings.app_name == "NexusRAG"
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.raw_data_dir == Path("data/raw")
    assert settings.processed_data_dir == Path("data/processed")
    assert not settings.raw_data_dir.exists()
    assert not settings.processed_data_dir.exists()


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = {
        "APP_NAME": "NexusRAG Test",
        "APP_ENV": "test",
        "LOG_LEVEL": "DEBUG",
        "RAW_DATA_DIR": "custom/raw",
        "PROCESSED_DATA_DIR": "custom/processed",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(f"NEXUS_RAG_{name}", value)

    settings = Settings()

    assert settings.app_name == "NexusRAG Test"
    assert settings.app_env == "test"
    assert settings.log_level == "DEBUG"
    assert settings.raw_data_dir == Path("custom/raw")
    assert settings.processed_data_dir == Path("custom/processed")


def test_dotenv_loading_and_environment_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Path(".env").write_text(
        "NEXUS_RAG_APP_NAME=From dotenv\n"
        "NEXUS_RAG_LOG_LEVEL=WARNING\n"
        "UNRELATED_SETTING=ignored\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NEXUS_RAG_LOG_LEVEL", "ERROR")

    settings = Settings()

    assert settings.app_name == "From dotenv"
    assert settings.log_level == "ERROR"


@pytest.mark.parametrize(
    ("variable", "value", "field"),
    [
        ("NEXUS_RAG_APP_NAME", "", "app_name"),
        ("NEXUS_RAG_APP_ENV", "unknown", "app_env"),
        ("NEXUS_RAG_LOG_LEVEL", "VERBOSE", "log_level"),
    ],
)
def test_invalid_settings_are_rejected(
    monkeypatch: pytest.MonkeyPatch, variable: str, value: str, field: str
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValidationError) as error:
        Settings()

    assert error.value.errors()[0]["loc"] == (field,)
