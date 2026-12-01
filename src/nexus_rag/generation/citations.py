"""Deterministic citation integrity checks; not semantic faithfulness grading."""

import re
from collections.abc import Sequence

from nexus_rag.generation.models import EvidenceBlock, ModelAnswer, SourceCitation


class CitationError(ValueError):
    """The model response cannot be linked consistently to provided evidence."""


def validate_citations(
    response: ModelAnswer,
    evidence: Sequence[EvidenceBlock],
) -> list[SourceCitation]:
    lookup = {block.evidence_id: block for block in evidence}
    markers = re.findall(r"\[(E[1-9][0-9]*)\]", response.answer)
    remaining = re.sub(r"\[E[1-9][0-9]*\]", "", response.answer)
    if "[" in remaining or "]" in remaining:
        raise CitationError("Only canonical single [E#] citation markers are allowed")
    declared = set(response.evidence_ids)
    cited = set(markers)
    if (declared | cited) - lookup.keys():
        raise CitationError("Response references evidence outside the provided context")
    if declared != cited:
        raise CitationError("Answer markers do not match declared evidence identifiers")
    if response.status == "answered" and not cited:
        raise CitationError("An answered response requires at least one valid citation")
    citations: list[SourceCitation] = []
    for identifier in dict.fromkeys(markers):
        block = lookup[identifier]
        chunk = block.retrieved.chunk
        citations.append(
            SourceCitation(
                evidence_id=identifier,
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                page_number=chunk.page_number,
                similarity_score=block.retrieved.score,
            )
        )
    return citations
