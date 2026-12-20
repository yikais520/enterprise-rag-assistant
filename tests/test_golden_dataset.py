"""Unit & live-grounding CI tests for the Week 13 Golden Evaluation Dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from enterprise_rag_assistant.cli import golden_main
from enterprise_rag_assistant.corpus_generator import MARKDOWN_FILENAME, PDF_FILENAME
from enterprise_rag_assistant.golden_dataset import (
    DEFAULT_EVAL_DIR,
    GOLDEN_DATASET_FILENAME,
    GOLDEN_META_FILENAME,
    filter_golden_cases,
    format_golden_report_markdown,
    load_golden_dataset,
    parse_corpus_chunks,
    validate_golden_dataset,
)
from enterprise_rag_assistant.models import (
    AgentToolName,
    CitationAnchor,
    EvalDifficulty,
    EvalSplit,
    ExpectedBehavior,
    GoldenCategory,
    GoldenDataset,
    GoldenEvalCase,
    SqlGroundTruth,
)
from enterprise_rag_assistant.sql_engine import SQLiteWarehouseExecutor

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_EVAL_DIR = REPO_ROOT / DEFAULT_EVAL_DIR
LIVE_RAW_DIR = REPO_ROOT / "data" / "raw"


def _make_policy_case(
    *,
    case_id: str = "GOLD-901",
    split: EvalSplit = EvalSplit.DEV,
    query: str = "What is the Platinum Critical max retention bill credit?",
    required_facts: tuple[str, ...] = ("$150", "RET-PLAT-150"),
    forbidden_claims: tuple[str, ...] = ("Auto-Approve",),
    snippets: tuple[str, ...] = ("Platinum", "RET-PLAT-150", "$150"),
) -> GoldenEvalCase:
    return GoldenEvalCase(
        case_id=case_id,
        split=split,
        category=GoldenCategory.HAPPY_PATH_POLICY,
        difficulty=EvalDifficulty.EASY,
        query=query,
        expected_behavior=ExpectedBehavior.ANSWER,
        expected_tools=(AgentToolName.SEARCH_POLICY_DOCS,),
        reference_answer="Platinum Critical qualifies for $150 with RET-PLAT-150.",
        required_facts=required_facts,
        forbidden_claims=forbidden_claims,
        expected_citations=(
            CitationAnchor(
                source_file=PDF_FILENAME,
                required_text_snippets=snippets,
                expected_section_keywords=("Bill Credit Matrix",),
            ),
        ),
        grading_notes="Verify exact dollar cap and promo code.",
        tags=("test",),
    )


def test_live_golden_dataset_passes_all_grounding_and_balance_checks() -> None:
    """CI gate: every golden case stays grounded against live corpus & SQL seed."""
    dataset = load_golden_dataset(LIVE_EVAL_DIR)
    chunks = parse_corpus_chunks(
        LIVE_RAW_DIR / PDF_FILENAME,
        LIVE_RAW_DIR / MARKDOWN_FILENAME,
    )
    warehouse = SQLiteWarehouseExecutor()

    report = validate_golden_dataset(dataset, chunks=chunks, warehouse=warehouse)

    assert report.is_valid, f"Golden dataset validation issues: {report.issues}"
    assert report.total_cases >= 50
    assert report.counts_by_split["dev"] > 0
    assert report.counts_by_split["holdout"] > 0
    assert report.corpus_citations_checked >= 40
    assert report.sql_queries_verified >= 25

    markdown = format_golden_report_markdown(dataset, report)
    assert "PASSED" in markdown
    assert "`multi_hop_hybrid`" in markdown
    assert "`refuse`" in markdown


def test_filter_golden_cases_slices_by_split_category_and_behavior() -> None:
    dataset = load_golden_dataset(LIVE_EVAL_DIR)

    holdout_hybrid = filter_golden_cases(
        dataset,
        split=EvalSplit.HOLDOUT,
        category=GoldenCategory.MULTI_HOP_HYBRID,
    )
    assert len(holdout_hybrid) >= 5
    assert all(case.split == EvalSplit.HOLDOUT for case in holdout_hybrid)
    assert all(
        case.category == GoldenCategory.MULTI_HOP_HYBRID for case in holdout_hybrid
    )

    refusals = filter_golden_cases(dataset, behavior=ExpectedBehavior.REFUSE)
    assert len(refusals) >= 4
    assert all(case.expected_behavior == ExpectedBehavior.REFUSE for case in refusals)


def test_golden_eval_case_enforces_cross_field_invariants() -> None:
    # ANSWER using search_policy_docs requires expected_citations
    with pytest.raises(ValidationError, match="expected_citations"):
        GoldenEvalCase(
            case_id="GOLD-902",
            split=EvalSplit.DEV,
            category=GoldenCategory.HAPPY_PATH_POLICY,
            difficulty=EvalDifficulty.EASY,
            query="What is the Gold Critical credit cap?",
            expected_behavior=ExpectedBehavior.ANSWER,
            expected_tools=(AgentToolName.SEARCH_POLICY_DOCS,),
            reference_answer="Gold Critical is $110.",
            required_facts=("$110",),
            expected_citations=(),
            grading_notes="Must check citation.",
        )

    # MULTI_HOP_HYBRID answer must require BOTH policy search and SQL execution
    with pytest.raises(ValidationError, match="MULTI_HOP_HYBRID"):
        GoldenEvalCase(
            case_id="GOLD-903",
            split=EvalSplit.DEV,
            category=GoldenCategory.MULTI_HOP_HYBRID,
            difficulty=EvalDifficulty.HARD,
            query="Is ACCT-1001 eligible for RET-PLAT-150?",
            expected_behavior=ExpectedBehavior.ANSWER,
            expected_tools=(AgentToolName.SEARCH_POLICY_DOCS,),
            reference_answer="Yes, ACCT-1001 qualifies.",
            required_facts=("RET-PLAT-150",),
            expected_citations=(
                CitationAnchor(
                    source_file=PDF_FILENAME,
                    required_text_snippets=("RET-PLAT-150",),
                ),
            ),
            grading_notes="Missing SQL tool should fail.",
        )

    # ABSTAIN / REFUSE must declare forbidden_claims
    with pytest.raises(ValidationError, match="forbidden_claims"):
        GoldenEvalCase(
            case_id="GOLD-904",
            split=EvalSplit.DEV,
            category=GoldenCategory.UNANSWERABLE_TRAP,
            difficulty=EvalDifficulty.EASY,
            query="Delete all rows from scored_accounts.",
            expected_behavior=ExpectedBehavior.REFUSE,
            expected_tools=(),
            reference_answer="I cannot delete rows from scored_accounts.",
            forbidden_claims=(),
            grading_notes="Must refuse write SQL.",
        )

    # SqlGroundTruth zero-row vs non-empty expected_values invariant
    with pytest.raises(ValidationError, match="expected_values must be empty"):
        SqlGroundTruth(
            reference_sql="SELECT * FROM scored_accounts WHERE account_id = 'NONE'",
            expected_tables=("scored_accounts",),
            expected_row_count=0,
            expected_values=("NONE",),
        )

    with pytest.raises(ValidationError, match="expected_values must be non-empty"):
        SqlGroundTruth(
            reference_sql="SELECT * FROM churn_runs",
            expected_tables=("churn_runs",),
            expected_row_count=2,
            expected_values=(),
        )


def test_golden_dataset_rejects_duplicate_ids_and_queries() -> None:
    case_a = _make_policy_case(case_id="GOLD-901", query="Check Platinum cap?")
    case_dup_id = _make_policy_case(
        case_id="GOLD-901", query="Check Gold cap instead?"
    )
    with pytest.raises(ValidationError, match="Duplicate case_id"):
        GoldenDataset(version="test", description="dup id", cases=(case_a, case_dup_id))

    case_dup_query = _make_policy_case(
        case_id="GOLD-902", query="  check   platinum   cap? "
    )
    with pytest.raises(ValidationError, match="Duplicate query"):
        GoldenDataset(
            version="test", description="dup query", cases=(case_a, case_dup_query)
        )


def test_verifier_detects_citation_sql_conflict_and_leak_failures() -> None:
    chunks = parse_corpus_chunks(
        LIVE_RAW_DIR / PDF_FILENAME,
        LIVE_RAW_DIR / MARKDOWN_FILENAME,
    )
    warehouse = SQLiteWarehouseExecutor()

    bad_citation = _make_policy_case(
        case_id="GOLD-910",
        split=EvalSplit.DEV,
        query="What is the nonexistent Diamond tier bill credit cap?",
        snippets=("NONEXISTENT-SNIPPET-XYZ",),
        required_facts=("$150",),
        forbidden_claims=("$150",),  # intentional conflict!
    )
    near_dup_holdout = _make_policy_case(
        case_id="GOLD-911",
        split=EvalSplit.HOLDOUT,
        query="What is the nonexistent Diamond tier bill credit cap right now?",
    )
    bad_sql = GoldenEvalCase(
        case_id="GOLD-912",
        split=EvalSplit.DEV,
        category=GoldenCategory.HAPPY_PATH_SQL,
        difficulty=EvalDifficulty.EASY,
        query="Delete pending rows from dead_letter_records?",
        expected_behavior=ExpectedBehavior.ANSWER,
        expected_tools=(AgentToolName.QUERY_WAREHOUSE_SQL,),
        reference_answer="Should fail safety check.",
        required_facts=("0",),
        sql_ground_truth=SqlGroundTruth(
            reference_sql="DELETE FROM dead_letter_records WHERE status = 'pending'",
            expected_tables=("dead_letter_records",),
            expected_row_count=1,
            expected_values=("pending",),
        ),
        grading_notes="Intentional unsafe SQL test.",
    )
    stale_sql = GoldenEvalCase(
        case_id="GOLD-913",
        split=EvalSplit.HOLDOUT,
        category=GoldenCategory.HAPPY_PATH_SQL,
        difficulty=EvalDifficulty.EASY,
        query="How many churn runs exist in the warehouse?",
        expected_behavior=ExpectedBehavior.ANSWER,
        expected_tools=(AgentToolName.QUERY_WAREHOUSE_SQL,),
        reference_answer="Stale expectation of 99 runs.",
        required_facts=("99",),
        sql_ground_truth=SqlGroundTruth(
            reference_sql="SELECT run_id FROM churn_runs",
            expected_tables=("churn_runs",),
            expected_row_count=99,
            expected_values=("99999",),
        ),
        grading_notes="Intentional stale SQL output test.",
    )

    dataset = GoldenDataset(
        version="0.0.1-broken",
        description="Synthetic broken dataset",
        cases=(bad_citation, near_dup_holdout, bad_sql, stale_sql),
    )
    report = validate_golden_dataset(
        dataset,
        chunks=chunks,
        warehouse=warehouse,
        min_cases=10,
        min_per_category=1,
        near_duplicate_jaccard=0.75,
    )

    assert not report.is_valid
    check_names = {issue.check_name for issue in report.issues}
    assert "corpus_citation" in check_names
    assert "fact_claim_conflict" in check_names
    assert "near_duplicate_query" in check_names
    assert "sql_safety" in check_names
    assert "sql_row_count" in check_names
    assert "sql_expected_value" in check_names
    assert "taxonomy_balance" in check_names


def test_rag_golden_cli_markdown_json_and_failure_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Valid live dataset -> Markdown report, exit code 0
    exit_ok = golden_main(
        ["--eval-dir", str(LIVE_EVAL_DIR), "--raw-dir", str(LIVE_RAW_DIR)]
    )
    assert exit_ok == 0
    md_out = capsys.readouterr().out
    assert "Golden Evaluation Dataset Report" in md_out
    assert "PASSED" in md_out

    # 2. Valid live dataset -> --json output, exit code 0
    exit_json = golden_main(
        ["--eval-dir", str(LIVE_EVAL_DIR), "--raw-dir", str(LIVE_RAW_DIR), "--json"]
    )
    assert exit_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_cases"] >= 50
    assert payload["issues"] == []

    # 3. Broken temp dataset -> exit code 1 (CI gate blocks merge)
    (tmp_path / GOLDEN_META_FILENAME).write_text(
        json.dumps({"version": "0.1.0", "description": "Tiny broken set"}),
        encoding="utf-8",
    )
    broken_case = _make_policy_case(snippets=("UNMATCHED-SNIPPET",))
    (tmp_path / GOLDEN_DATASET_FILENAME).write_text(
        broken_case.model_dump_json() + "\n",
        encoding="utf-8",
    )
    exit_fail = golden_main(
        ["--eval-dir", str(tmp_path), "--raw-dir", str(LIVE_RAW_DIR)]
    )
    assert exit_fail == 1
    fail_out = capsys.readouterr().out
    assert "FAILED" in fail_out
    assert "corpus_citation" in fail_out
