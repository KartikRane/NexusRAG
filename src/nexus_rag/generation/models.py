"""Separate untrusted model responses from application-owned provenance."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nexus_rag.retrieval.models import RetrievedChunk

EvidenceID = Annotated[str, Field(pattern=r"^E[1-9][0-9]*$")]


class ModelAnswer(BaseModel):
    """The model may reference evidence IDs, but cannot supply source metadata."""

    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1)
    evidence_ids: list[EvidenceID]

    @field_validator("answer")
    @classmethod
    def nonblank_answer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Answer must contain text")
        return value.strip()


class EvidenceBlock(BaseModel):
    evidence_id: EvidenceID
    retrieved: RetrievedChunk


class ExcludedEvidence(BaseModel):
    chunk_id: str
    reason: Literal["duplicate", "context_budget"]


class ContextBundle(BaseModel):
    evidence: list[EvidenceBlock] = Field(default_factory=list)
    excluded: list[ExcludedEvidence] = Field(default_factory=list)
    estimated_input_tokens: int
    schema_overhead_estimate: int
    output_token_reservation: int
    estimator: str = "utf8-bytes-v1 plus 256 message-framing units; approximate"


class SourceCitation(BaseModel):
    evidence_id: EvidenceID
    chunk_id: str
    source: str
    page_number: int | None
    similarity_score: float


class TokenUsage(BaseModel):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class LLMResponse(BaseModel):
    answer: ModelAnswer
    reported_model: str | None = None
    usage: TokenUsage | None = None


class RAGResult(BaseModel):
    question: str
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[SourceCitation]
    citation_integrity_validated: Literal[True] = True
    retrieved_chunks: list[RetrievedChunk]
    context: ContextBundle
    abstention_reason: (
        Literal["no_retrieved_evidence", "context_budget", "model"] | None
    ) = None
    retrieval_latency_seconds: float
    generation_latency_seconds: float
    total_latency_seconds: float
    generation_attempted: bool
    provider: str
    model: str
    reported_model: str | None = None
    usage: TokenUsage | None = None
    prompt_version: str = "baseline-rag-v1"


class RAGFailure(BaseModel):
    status: Literal["operational_error"] = "operational_error"
    question: str
    stage: str
    error_code: str
    message: str
    retrieved_chunks: list[RetrievedChunk]
    context: ContextBundle | None
    retrieval_latency_seconds: float | None
    generation_latency_seconds: float | None
    total_latency_seconds: float
    generation_attempted: bool
    provider: str
    model: str

    model_response: ModelAnswer | None = None
    raw_model_output: str | None = None
    usage: TokenUsage | None = None
    reported_model: str | None = None
