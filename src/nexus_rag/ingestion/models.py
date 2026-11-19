"""JSON-compatible ingestion records and deterministic identifiers."""

import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

FileType = Literal["pdf", "md", "txt"]


def stable_id(*parts: str | int | None) -> str:
    """Hash an unambiguous, versioned sequence rather than Python's salted hash."""
    value = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_source(value: str) -> str:
    """Keep provenance portable and confined to the corpus-relative namespace."""
    path = PurePosixPath(value)
    if (
        not value
        or value == "."
        or path.is_absolute()
        or PureWindowsPath(value).drive
        or "\\" in value
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError("source must be a normalized relative POSIX file path")
    return value


class Document(BaseModel):
    """A loaded text file or one PDF page; PDF pages share a file document_id."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    source: str
    filename: str
    file_type: FileType
    content: str
    page_number: int | None = Field(default=None, ge=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    _source_is_relative = field_validator("source")(validate_source)


class DocumentChunk(BaseModel):
    """An exact slice [start_offset:end_offset] of a normalized file or PDF page."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    source: str
    filename: str
    file_type: FileType
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    character_count: int = Field(gt=0)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    _source_is_relative = field_validator("source")(validate_source)

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.character_count != len(self.content):
            raise ValueError("character_count must equal len(content)")
        if self.end_offset - self.start_offset != self.character_count:
            raise ValueError("offset range must equal character_count")
        if not self.content.strip():
            raise ValueError("chunk content must contain non-whitespace text")
        return self


class ProcessingIssue(BaseModel):
    """A safe diagnostic, without absolute paths or document contents."""

    severity: Literal["warning", "error"]
    code: str
    source: str | None = None
    page_number: int | None = None
    message: str


class IngestionReport(BaseModel):
    """File outcomes partition discovered_files; characters exclude overlap."""

    discovered_files: int = 0
    successful_files: int = 0
    skipped_files: int = 0
    failed_files: int = 0
    document_records: int = 0
    total_chunks: int = 0
    total_processed_characters: int = 0
    total_chunk_characters: int = 0
    average_chunk_length: float = 0.0
    duration_seconds: float = 0.0
    chunk_size: int
    chunk_overlap: int
    issues: list[ProcessingIssue] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)
