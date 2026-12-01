"""Minimal typed integration boundaries for retrieval and generation."""

from typing import Protocol

from langchain_core.prompt_values import ChatPromptValue

from nexus_rag.generation.models import LLMResponse, TokenUsage
from nexus_rag.retrieval.models import RetrievedChunk


class LLM(Protocol):
    def generate(self, prompt: ChatPromptValue) -> LLMResponse: ...


class Retriever(Protocol):
    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]: ...


class ProviderError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        raw_output: str | None = None,
        usage: TokenUsage | None = None,
        reported_model: str | None = None,
    ) -> None:
        self.code = code
        self.raw_output = raw_output
        self.usage = usage
        self.reported_model = reported_model
        super().__init__(message)
