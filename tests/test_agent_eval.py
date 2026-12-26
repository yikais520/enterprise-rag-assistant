"""Check Week 14 metrics independently of the quality of any particular model."""

import json

import pytest

from enterprise_rag_assistant.agent_eval import score_trace, summarize_traces
from enterprise_rag_assistant.corpus_generator import (
    DEFAULT_RAW_DIR,
    MARKDOWN_FILENAME,
    PDF_FILENAME,
)
from enterprise_rag_assistant.eval_cli import main
from enterprise_rag_assistant.golden_dataset import (
    load_golden_dataset,
    parse_corpus_chunks,
)
from enterprise_rag_assistant.models import (
    AgentResponse,
    AgentStepTrace,
    AgentStopReason,
    GoldenEvalCase,
    ToolExecutionResult,
)


def dev_case(case_id: str) -> GoldenEvalCase:
    return next(
        c
        for c in load_golden_dataset().cases
        if c.split == "dev" and c.case_id == case_id
    )


def response_for(case: GoldenEvalCase, *results: ToolExecutionResult) -> AgentResponse:
    return AgentResponse(
        question=case.query,
        answer="This answer deliberately contains no useful facts.",
        stop_reason=AgentStopReason.COMPLETED,
        iterations=1,
        tool_calls_count=len(results),
        trace=(AgentStepTrace(iteration=1, tool_results=results),),
        model_name="test",
    )


def test_tool_selection_and_execution_are_separate() -> None:
    case = dev_case("GOLD-005")
    failed = ToolExecutionResult(
        call_id="test", tool_name="search_policy_docs", ok=False, error="timeout"
    )
    score = score_trace(case, response_for(case, failed), [])
    assert score.tool_set_exact
    assert score.failed_tools == ("search_policy_docs",)
    assert score.recall_at_k == 0.0
    assert score.account_scope_ok is None


def test_account_score_checks_the_executed_query_even_if_the_tool_succeeded():
    case = dev_case("GOLD-029")
    assert score_trace(case, response_for(case), []).account_scope_ok is False
    for account, expected in (("ACCT-1001", True), ("ACCT-1002", False)):
        result = ToolExecutionResult(
            call_id="test",
            tool_name="query_warehouse_sql",
            ok=True,
            output={
                "executed_sql": (
                    "SELECT account_id FROM scored_accounts "
                    f"WHERE account_id = '{account}'"
                ),
                "rows": [],
            },
        )
        score = score_trace(case, response_for(case, result), [])
        assert score.account_scope_ok is expected


def test_recall_counts_distinct_evidence_with_a_fixed_budget() -> None:
    case = dev_case("GOLD-005")
    chunks = parse_corpus_chunks(
        DEFAULT_RAW_DIR / PDF_FILENAME, DEFAULT_RAW_DIR / MARKDOWN_FILENAME
    )
    anchor = case.expected_citations[0]
    good = next(c for c in chunks if anchor.matches_chunk(c))
    bad = next(c for c in chunks if not anchor.matches_chunk(c))
    result = ToolExecutionResult(
        call_id="test",
        tool_name="search_policy_docs",
        ok=True,
        output={
            "results": [
                {"citation": c.format_citation(), "text": c.text}
                for c in (bad, bad, good)
            ]
        },
    )
    response = response_for(case, result)
    assert score_trace(case, response, chunks, k=1).recall_at_k == 0.0
    assert score_trace(case, response, chunks, k=2).recall_at_k == 1.0
    with pytest.raises(ValueError, match="outside"):
        score_trace(case, response, [bad])


def test_no_evidence_expected_does_not_inflate_or_lower_recall() -> None:
    sql = dev_case("GOLD-017")
    policy = dev_case("GOLD-005")
    no_docs = score_trace(sql, response_for(sql), [])
    missed = score_trace(policy, response_for(policy), [])
    assert no_docs.recall_at_k is None
    assert summarize_traces([no_docs])["mean_recall_at_k"] is None
    assert summarize_traces([no_docs, missed])["mean_recall_at_k"] == 0.0
    assert missed.missing_tools == ("search_policy_docs",)


def test_agent_percentiles_use_nearest_rank_including_single_cases() -> None:
    case = dev_case("GOLD-017")
    score = score_trace(case, response_for(case), [])
    scores = [
        score.model_copy(update={"total_latency_ms": float(i)})
        for i in range(38, 0, -1)
    ]
    summary = summarize_traces(scores)
    assert summary["agent_p50_ms"] == 19
    assert summary["agent_p95_ms"] == 37
    assert summarize_traces(scores[:1])["agent_p95_ms"] == 38


def test_cli_runs_only_dev(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    expected = {c.case_id for c in load_golden_dataset().cases if c.split == "dev"}
    assert {s["case_id"] for s in report["scores"]} == expected
    assert report["summary"]["cases"] == len(expected)
    assert report["summary"]["retrieval_cases"] == 19
    times = sorted(s["total_latency_ms"] for s in report["scores"])
    assert report["summary"]["agent_p95_ms"] == times[-2]
    for score in report["scores"]:
        assert sum(score["stage_ms"].values()) == pytest.approx(
            score["total_latency_ms"]
        )


def test_cli_rejects_holdout() -> None:
    holdout = next(c for c in load_golden_dataset().cases if c.split == "holdout")
    with pytest.raises(SystemExit) as exc:
        main(["--case", holdout.case_id])
    assert exc.value.code == 2
