"""Whole-block context selection with explicitly approximate token budgeting."""

from collections.abc import Sequence

from nexus_rag.config import Settings
from nexus_rag.generation.models import ContextBundle, EvidenceBlock, ExcludedEvidence
from nexus_rag.generation.prompts import RESPONSE_SCHEMA, evidence_json, render_prompt
from nexus_rag.retrieval.models import RetrievedChunk


def estimated_prompt_tokens(question: str, evidence: Sequence[EvidenceBlock]) -> int:
    messages = render_prompt(question, evidence).to_messages()
    return sum(len(str(message.content).encode("utf-8")) for message in messages) + 256


def build_context(
    question: str,
    retrieved: Sequence[RetrievedChunk],
    settings: Settings,
) -> ContextBundle:
    """Count UTF-8 bytes as conservative estimate units, not exact LLM tokens.

    Full rendered messages, an additional wire-schema allowance, and reserved
    output tokens must fit the configured window. Never split an evidence block.
    """
    schema_estimate = len(RESPONSE_SCHEMA.encode("utf-8"))
    reserved = settings.llm_max_output_tokens
    base_estimate = estimated_prompt_tokens(question, [])
    if base_estimate + schema_estimate + reserved > settings.llm_context_window:
        raise ValueError(
            "Prompt estimate exceeds window; shorten question or increase window"
        )
    included: list[EvidenceBlock] = []
    excluded: list[ExcludedEvidence] = []
    seen: dict[str, RetrievedChunk] = {}
    next_id = 1
    for result in sorted(retrieved, key=lambda item: item.rank):
        identifier = result.chunk.chunk_id
        if identifier in seen:
            if seen[identifier].chunk != result.chunk:
                raise ValueError("Conflicting payloads share the same chunk identifier")
            excluded.append(ExcludedEvidence(chunk_id=identifier, reason="duplicate"))
            continue
        seen[identifier] = result
        block = EvidenceBlock(evidence_id=f"E{next_id}", retrieved=result)
        next_id += 1
        candidate = [*included, block]
        context_estimate = len(evidence_json(candidate).encode("utf-8")) - 2
        input_estimate = estimated_prompt_tokens(question, candidate)
        if (
            context_estimate > settings.llm_context_budget
            or input_estimate + schema_estimate + reserved > settings.llm_context_window
        ):
            excluded.append(
                ExcludedEvidence(chunk_id=identifier, reason="context_budget")
            )
            continue
        included.append(block)
    return ContextBundle(
        evidence=included,
        excluded=excluded,
        estimated_input_tokens=estimated_prompt_tokens(question, included),
        schema_overhead_estimate=schema_estimate,
        output_token_reservation=reserved,
    )
