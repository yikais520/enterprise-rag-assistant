"""Week 14. Measure the agent's decisions separately from its final prose."""

from collections.abc import Sequence
from statistics import mean

from pydantic import BaseModel, ConfigDict

from enterprise_rag_assistant.models import (
    AgentResponse,
    AgentToolName,
    DocumentChunk,
    GoldenEvalCase,
)


class TraceScore(BaseModel):
    """Observable actions only. A perfect trace can still yield a wrong answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    missing_tools: tuple[str, ...]
    extra_tools: tuple[str, ...]
    failed_tools: tuple[str, ...]
    tool_set_exact: bool
    anchors_found: int
    anchors_expected: int
    recall_at_k: float | None


def score_trace(
    case: GoldenEvalCase,
    response: AgentResponse,
    chunks: Sequence[DocumentChunk],
    *,
    k: int = 3,
) -> TraceScore:
    """Compare attempted tools and the first k distinct retrieved chunks to gold."""
    if k < 1:
        raise ValueError("k must be positive")
    if response.question != case.query:
        raise ValueError("Question does not match the golden case")

    # A section can span chunks with the same citation. Match the full text too.
    corpus = {(chunk.format_citation(), chunk.text): chunk for chunk in chunks}
    retrieved: dict[str, DocumentChunk] = {}
    attempted: set[str] = set()
    failed: set[str] = set()
    for step in response.trace:
        for result in step.tool_results:
            attempted.add(result.tool_name)
            if not result.ok:
                failed.add(result.tool_name)
                continue
            if result.tool_name == AgentToolName.SEARCH_POLICY_DOCS:
                for hit in result.output["results"]:
                    chunk = corpus.get((hit["citation"], hit["text"]))
                    if chunk is None:
                        raise ValueError("Trace contains evidence outside this corpus")
                    retrieved[chunk.chunk_id] = chunk

    expected = set(map(str, case.expected_tools))
    top_k = list(retrieved.values())[:k]
    found = sum(
        any(anchor.matches_chunk(chunk) for chunk in top_k)
        for anchor in case.expected_citations
    )
    total = len(case.expected_citations)
    return TraceScore(
        case_id=case.case_id,
        missing_tools=tuple(sorted(expected - attempted)),
        extra_tools=tuple(sorted(attempted - expected)),
        failed_tools=tuple(sorted(failed)),
        tool_set_exact=attempted == expected,
        anchors_found=found,
        anchors_expected=total,
        recall_at_k=found / total if total else None,
    )


def summarize_traces(scores: Sequence[TraceScore]) -> dict[str, int | float | None]:
    """Macro-average over eligible questions, excluding cases with no anchors."""
    if not scores:
        raise ValueError("Cannot summarize zero cases")
    recalls = [s.recall_at_k for s in scores if s.recall_at_k is not None]
    return {
        "cases": len(scores),
        "exact_tool_sets": sum(s.tool_set_exact for s in scores),
        "tool_selection_accuracy": mean(s.tool_set_exact for s in scores),
        "cases_with_tool_errors": sum(bool(s.failed_tools) for s in scores),
        "retrieval_cases": len(recalls),
        "mean_recall_at_k": mean(recalls) if recalls else None,
    }
