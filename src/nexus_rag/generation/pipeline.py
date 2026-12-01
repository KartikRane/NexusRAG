"""Synchronous, stateless baseline RAG with explicit operational failures."""

from time import perf_counter

from pydantic import ValidationError

from nexus_rag.config import Settings
from nexus_rag.generation.base import LLM, ProviderError, Retriever
from nexus_rag.generation.citations import CitationError, validate_citations
from nexus_rag.generation.context import build_context
from nexus_rag.generation.models import (
    ContextBundle,
    LLMResponse,
    RAGFailure,
    RAGResult,
)
from nexus_rag.generation.ollama_provider import OllamaProvider
from nexus_rag.generation.prompts import PROMPT_VERSION, render_prompt
from nexus_rag.retrieval.dense_retriever import DenseRetriever
from nexus_rag.retrieval.models import RetrievedChunk


class RAGExecutionError(RuntimeError):
    def __init__(self, failure: RAGFailure) -> None:
        self.failure = failure
        super().__init__(failure.message)


class BaselineRAG:
    def __init__(
        self,
        settings: Settings,
        *,
        retriever: Retriever | None = None,
        llm: LLM | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm or OllamaProvider(settings)

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> RAGResult:
        started = perf_counter()
        stage = "question_validation"
        retrieved: list[RetrievedChunk] = []
        context: ContextBundle | None = None
        retrieval_latency: float | None = None
        generation_latency: float | None = None
        response: LLMResponse | None = None
        attempted = False
        owned_retriever: DenseRetriever | None = None
        try:
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Question must contain non-whitespace text")
            # Fail impossible prompt budgets before retrieval/model initialization.
            build_context(question, [], self.settings)
            stage = "retrieval"
            retriever = self.retriever
            if retriever is None:
                owned_retriever = DenseRetriever(self.settings)
                retriever = owned_retriever
            part_started = perf_counter()
            try:
                retrieved = retriever.search(
                    question, top_k=top_k, score_threshold=score_threshold
                )
            finally:
                retrieval_latency = perf_counter() - part_started
            stage = "context"
            context = build_context(question, retrieved, self.settings)
            if not context.evidence:
                return RAGResult(
                    question=question,
                    status="insufficient_evidence",
                    answer="The evidence is insufficient to answer this question.",
                    citations=[],
                    retrieved_chunks=retrieved,
                    context=context,
                    abstention_reason="no_retrieved_evidence"
                    if not retrieved
                    else "context_budget",
                    retrieval_latency_seconds=retrieval_latency,
                    generation_latency_seconds=0.0,
                    total_latency_seconds=perf_counter() - started,
                    generation_attempted=False,
                    provider=self.settings.llm_provider,
                    model=self.settings.llm_model,
                    prompt_version=PROMPT_VERSION,
                )
            prompt = render_prompt(question, context.evidence)
            stage = "generation"
            attempted = True
            part_started = perf_counter()
            try:
                response = self.llm.generate(prompt)
                response = LLMResponse.model_validate(response)
            finally:
                generation_latency = perf_counter() - part_started
            stage = "citations"
            citations = validate_citations(response.answer, context.evidence)
            return RAGResult(
                question=question,
                status=response.answer.status,
                answer=response.answer.answer,
                citations=citations,
                retrieved_chunks=retrieved,
                context=context,
                abstention_reason="model"
                if response.answer.status == "insufficient_evidence"
                else None,
                retrieval_latency_seconds=retrieval_latency,
                generation_latency_seconds=generation_latency,
                total_latency_seconds=perf_counter() - started,
                generation_attempted=True,
                provider=self.settings.llm_provider,
                model=self.settings.llm_model,
                reported_model=response.reported_model,
                usage=response.usage,
                prompt_version=PROMPT_VERSION,
            )
        except Exception as error:
            code = f"{stage}_error"
            message = f"RAG failed at {stage} ({type(error).__name__})"
            if isinstance(error, ProviderError):
                code, message = error.code, str(error)
            elif isinstance(error, CitationError):
                code, message = "citation_error", str(error)
            elif isinstance(error, ValidationError):
                code, message = (
                    "invalid_response",
                    "Generated response failed schema validation",
                )
            elif isinstance(error, ValueError):
                message = str(error)
            failure = RAGFailure(
                question=question if isinstance(question, str) else "",
                stage=stage,
                error_code=code,
                message=message,
                retrieved_chunks=retrieved,
                context=context,
                retrieval_latency_seconds=retrieval_latency,
                generation_latency_seconds=generation_latency,
                total_latency_seconds=perf_counter() - started,
                generation_attempted=attempted,
                provider=self.settings.llm_provider,
                model=self.settings.llm_model,
                model_response=response.answer if response is not None else None,
                raw_model_output=getattr(error, "raw_output", None),
                usage=response.usage
                if response is not None
                else getattr(error, "usage", None),
                reported_model=response.reported_model
                if response is not None
                else getattr(error, "reported_model", None),
            )
            raise RAGExecutionError(failure) from error
        finally:
            if owned_retriever is not None:
                owned_retriever.close()
