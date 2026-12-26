"""Week 16. Regression checks for the fixed v1 development benchmark."""

from collections.abc import Mapping, Sequence
from math import isfinite

from enterprise_rag_assistant.agent_eval import TraceScore
from enterprise_rag_assistant.answer_judge import AnswerGrade, SupportGrade
from enterprise_rag_assistant.models import (
    AgentResponse,
    AgentStopReason,
    AgentToolName,
    ExpectedBehavior,
    GoldenEvalCase,
)

MIN_RECALL = 0.80
MIN_FAITHFULNESS = 1.0


def grade_extracts(case: GoldenEvalCase, response: AgentResponse) -> AnswerGrade:
    """Check the offline renderer against actual tool evidence, without a model."""
    if response.stop_reason == AgentStopReason.BLOCKED:
        return AnswerGrade(
            case_id=case.case_id,
            support=SupportGrade(verdict="no_claims", reason="Policy refusal."),
        )

    # Check individual displayed facts, independent of order and completeness.
    allowed: set[str] = set()
    for step in response.trace:
        for result in step.tool_results:
            if not result.ok:
                continue
            if result.tool_name == AgentToolName.SEARCH_POLICY_DOCS:
                for hit in result.output["results"]:
                    text = hit["text"].replace("\n", " ")
                    prefix = f"  - {hit['citation']}: "
                    allowed.update((prefix + text, prefix + text[:180] + "..."))
            elif result.tool_name == AgentToolName.QUERY_WAREHOUSE_SQL:
                rows = result.output["rows"]
                sql = result.output["executed_sql"]
                allowed.add(f"- Warehouse SQL returned {len(rows)} row(s): `{sql}`")
                for row in rows:
                    allowed.add("  - " + ", ".join(f"{k}={v}" for k, v in row.items()))

    headers = {"Grounded Summary (offline synthesis):", "- Relevant policy citations:"}
    claims = [line for line in response.answer.splitlines() if line not in headers]
    if not claims:
        support = SupportGrade(verdict="no_claims", reason="No evidence displayed.")
    elif all(line in allowed for line in claims):
        support = SupportGrade(
            verdict="supported", reason="All lines match tool evidence."
        )
    else:
        support = SupportGrade(verdict="unsupported", reason="Unverified output line.")
    return AnswerGrade(case_id=case.case_id, support=support)


def gate_failures(
    cases: Sequence[GoldenEvalCase],
    scores: Sequence[TraceScore],
    grades: Sequence[AnswerGrade],
    summary: Mapping[str, int | float | None],
) -> list[str]:
    """Cost is reported separately. Missing evidence cannot pass a quality floor."""
    failures: list[str] = []
    ids = {case.case_id for case in cases}
    if (
        len(ids) != 38
        or len(cases) != 38
        or len(scores) != 38
        or len(grades) != 38
        or {s.case_id for s in scores} != ids
        or {g.case_id for g in grades} != ids
        or summary.get("retrieval_cases") != 19
        or summary.get("account_scope_cases") != 8
    ):
        failures.append("Incomplete development benchmark or changed case counts")
    required = {
        c.case_id for c in cases if c.expected_behavior == ExpectedBehavior.ANSWER
    }
    for grade in grades:
        if grade.errors or grade.support is None:
            failures.append(f"{grade.case_id} missing or failed grade")
        elif grade.support.verdict == "no_claims" and grade.case_id in required:
            failures.append(f"{grade.case_id} expected an answer with evidence")
        elif grade.support.verdict == "unsupported":
            failures.append(f"{grade.case_id} unsupported claim")

    for key, label, floor in (
        ("mean_recall_at_k", "Recall@3", MIN_RECALL),
        ("faithfulness", "Faithfulness", MIN_FAITHFULNESS),
        ("account_scope_accuracy", "Account scope", 1.0),
    ):
        value = summary.get(key)
        if value is None or not isfinite(value) or not 0 <= value <= 1:
            failures.append(f"{label} missing or invalid")
        elif value < floor:
            failures.append(f"{label} {value:.2%} below {floor:.0%}")

    # A gain on another case must not hide losing the 90-day exception.
    if not any(s.case_id == "GOLD-030" and s.recall_at_k == 1 for s in scores):
        failures.append("GOLD-030 missing the 90-day credit exception")
    return failures
