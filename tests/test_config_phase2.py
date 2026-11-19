"""Keep Phase 1 tests intact while testing the extended settings contract."""

import pytest
from pydantic import ValidationError

from nexus_rag.config import Settings


def test_chunking_defaults() -> None:
    settings = Settings()
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 200


def test_chunking_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEXUS_RAG_CHUNK_SIZE", "400")
    monkeypatch.setenv("NEXUS_RAG_CHUNK_OVERLAP", "80")
    assert Settings().chunk_size == 400
    assert Settings().chunk_overlap == 80


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 101)]
)
def test_invalid_chunking_configuration(size: int, overlap: int) -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_size=size, chunk_overlap=overlap)
