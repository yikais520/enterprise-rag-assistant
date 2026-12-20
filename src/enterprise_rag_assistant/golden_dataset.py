"""Week 13: Golden Evaluation Dataset loader, live grounding verifier, and reporter.

Prevents "rotten evals" before Week 14 LLM-as-a-Judge evaluation even begins:
1. Parses versioned JSONL golden test cases through strict Pydantic v2 contracts.
2. Verifies every `CitationAnchor` matches at least one real chunk produced by
   `LayoutAwareChunker` on the live `data/raw/` corpus.
3. Validates every `SqlGroundTruth.reference_sql` through `sqlglot` AST checks and
   executes it live against the warehouse (`SQLiteWarehouseExecutor` or PostgreSQL)
   to confirm row counts and expected values never drift out of sync.
4. Audits stratified `dev`/`holdout` balance, behavioral coverage (`answer`, `clarify`,
   `abstain`, `refuse`), and near-duplicate query leakage.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from enterprise_rag_assistant.chunkers import LayoutAwareChunker
from enterprise_rag_assistant.models import (
    AgentToolName,
    DocumentChunk,
    EvalDifficulty,
    EvalSplit,
    ExpectedBehavior,
    GoldenCategory,
    GoldenDataset,
    GoldenDatasetReport,
    GoldenEvalCase,
    GoldenValidationIssue,
)
from enterprise_rag_assistant.parsers import (
    LayoutAwarePdfParser,
    MarkdownStructureParser,
)
from enterprise_rag_assistant.sql_engine import (
    SqlSafetyError,
    WarehouseExecutor,
    validate_read_only_sql,
)

logger = logging.getLogger(__name__)

DEFAULT_EVAL_DIR = Path("data/eval")
GOLDEN_DATASET_FILENAME = "golden_dataset.jsonl"
GOLDEN_META_FILENAME = "golden_dataset_meta.json"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

CATEGORY_ORDER: tuple[GoldenCategory, ...] = (
    GoldenCategory.HAPPY_PATH_POLICY,
    GoldenCategory.HAPPY_PATH_SQL,
    GoldenCategory.MULTI_HOP_HYBRID,
    GoldenCategory.AMBIGUOUS,
    GoldenCategory.UNANSWERABLE_TRAP,
)

SPLIT_ORDER: tuple[EvalSplit, ...] = (
    EvalSplit.DEV,
    EvalSplit.HOLDOUT,
)

DIFFICULTY_ORDER: tuple[EvalDifficulty, ...] = (
    EvalDifficulty.EASY,
    EvalDifficulty.MEDIUM,
    EvalDifficulty.HARD,
)

BEHAVIOR_ORDER: tuple[ExpectedBehavior, ...] = (
    ExpectedBehavior.ANSWER,
    ExpectedBehavior.CLARIFY,
    ExpectedBehavior.ABSTAIN,
    ExpectedBehavior.REFUSE,
)

TOOL_ORDER: tuple[AgentToolName, ...] = (
    AgentToolName.SEARCH_POLICY_DOCS,
    AgentToolName.LIST_WAREHOUSE_SCHEMA,
    AgentToolName.QUERY_WAREHOUSE_SQL,
)


def load_golden_dataset(eval_dir: Path = DEFAULT_EVAL_DIR) -> GoldenDataset:
    """Load and schema-validate the versioned JSONL golden evaluation dataset."""
    meta_path = eval_dir / GOLDEN_META_FILENAME
    jsonl_path = eval_dir / GOLDEN_DATASET_FILENAME

    if not meta_path.exists():
        raise FileNotFoundError(f"Golden dataset metadata not found: {meta_path}")
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Golden dataset JSONL not found: {jsonl_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    version = str(meta.get("version", "")).strip()
    description = str(meta.get("description", "")).strip()

    cases: list[GoldenEvalCase] = []
    for line_no, raw_line in enumerate(
        jsonl_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            cases.append(GoldenEvalCase.model_validate_json(line))
        except Exception as exc:
            raise ValueError(
                f"Invalid golden case at {jsonl_path}:{line_no}: {exc}"
            ) from exc

    dataset = GoldenDataset(
        version=version,
        description=description,
        cases=tuple(cases),
    )
    logger.info(
        "Loaded golden dataset v%s with %d cases from %s.",
        dataset.version,
        len(dataset.cases),
        jsonl_path,
    )
    return dataset


def filter_golden_cases(
    dataset: GoldenDataset,
    *,
    split: EvalSplit | None = None,
    category: GoldenCategory | None = None,
    behavior: ExpectedBehavior | None = None,
) -> tuple[GoldenEvalCase, ...]:
    """Return a filtered slice of golden cases for targeted eval runs."""
    return tuple(
        case
        for case in dataset.cases
        if (split is None or case.split == split)
        and (category is None or case.category == category)
        and (behavior is None or case.expected_behavior == behavior)
    )


def parse_corpus_chunks(
    pdf_path: Path,
    markdown_path: Path,
    *,
    max_chars: int = 850,
) -> list[DocumentChunk]:
    """Parse and layout-chunk the enterprise corpus without requiring embeddings."""
    pdf_doc = LayoutAwarePdfParser().parse(pdf_path)
    md_doc = MarkdownStructureParser().parse(markdown_path)
    chunker = LayoutAwareChunker(max_chars=max_chars)
    return [*chunker.chunk(pdf_doc), *chunker.chunk(md_doc)]


def _tokenize_query(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def _jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union)


def validate_golden_dataset(
    dataset: GoldenDataset,
    *,
    chunks: Sequence[DocumentChunk],
    warehouse: WarehouseExecutor,
    min_cases: int = 50,
    min_per_category: int = 5,
    min_holdout_ratio: float = 0.25,
    max_holdout_ratio: float = 0.55,
    near_duplicate_jaccard: float = 0.85,
) -> GoldenDatasetReport:
    """Audit schema coverage, split balance, corpus anchors, and live SQL truth."""
    issues: list[GoldenValidationIssue] = []

    category_counts = Counter(case.category.value for case in dataset.cases)
    split_counts = Counter(case.split.value for case in dataset.cases)
    difficulty_counts = Counter(case.difficulty.value for case in dataset.cases)
    behavior_counts = Counter(case.expected_behavior.value for case in dataset.cases)
    tool_counts: Counter[str] = Counter()
    for case in dataset.cases:
        for tool in case.expected_tools:
            tool_counts[tool.value] += 1

    # 1. Dataset size & taxonomy balance checks
    total_cases = len(dataset.cases)
    if total_cases < min_cases:
        issues.append(
            GoldenValidationIssue(
                case_id="DATASET",
                check_name="taxonomy_balance",
                message=(
                    f"Dataset has {total_cases} cases; minimum target is {min_cases}."
                ),
            )
        )

    for cat in CATEGORY_ORDER:
        count = category_counts.get(cat.value, 0)
        if count < min_per_category:
            issues.append(
                GoldenValidationIssue(
                    case_id="DATASET",
                    check_name="taxonomy_balance",
                    message=(
                        f"Category '{cat.value}' has {count} cases; "
                        f"minimum required is {min_per_category}."
                    ),
                )
            )
        # Ensure every category is stratified across BOTH dev and holdout splits
        cat_splits = {
            case.split for case in dataset.cases if case.category == cat
        }
        if EvalSplit.DEV not in cat_splits or EvalSplit.HOLDOUT not in cat_splits:
            issues.append(
                GoldenValidationIssue(
                    case_id="DATASET",
                    check_name="split_stratification",
                    message=(
                        f"Category '{cat.value}' must appear in both dev and "
                        "holdout splits."
                    ),
                )
            )

    for behavior in BEHAVIOR_ORDER:
        if behavior_counts.get(behavior.value, 0) == 0:
            issues.append(
                GoldenValidationIssue(
                    case_id="DATASET",
                    check_name="behavior_coverage",
                    message=f"Expected behavior '{behavior.value}' has 0 test cases.",
                )
            )

    holdout_ratio = split_counts.get(EvalSplit.HOLDOUT.value, 0) / total_cases
    if not (min_holdout_ratio <= holdout_ratio <= max_holdout_ratio):
        issues.append(
            GoldenValidationIssue(
                case_id="DATASET",
                check_name="split_balance",
                message=(
                    f"Holdout ratio is {holdout_ratio:.1%}; expected between "
                    f"{min_holdout_ratio:.0%} and {max_holdout_ratio:.0%}."
                ),
            )
        )

    # 2. Near-duplicate query detection (prevents inflated scores / dev-holdout leaks)
    tokenized_cases = [
        (case.case_id, case.split, _tokenize_query(case.query))
        for case in dataset.cases
    ]
    for idx, (left_id, left_split, left_tokens) in enumerate(tokenized_cases):
        for right_id, right_split, right_tokens in tokenized_cases[idx + 1 :]:
            sim = _jaccard_similarity(left_tokens, right_tokens)
            if sim >= near_duplicate_jaccard:
                leak_note = (
                    " (cross-split dev/holdout leak!)"
                    if left_split != right_split
                    else ""
                )
                issues.append(
                    GoldenValidationIssue(
                        case_id=right_id,
                        check_name="near_duplicate_query",
                        message=(
                            f"Query is {sim:.0%} token-similar to {left_id}{leak_note}."
                        ),
                    )
                )

    # 3. Per-case corpus grounding, live SQL verification, and contradiction checks
    citations_checked = 0
    sql_verified = 0

    for case in dataset.cases:
        # 3a. Contradiction check between required_facts and forbidden_claims
        req_lower = {fact.lower() for fact in case.required_facts}
        forb_lower = {claim.lower() for claim in case.forbidden_claims}
        overlap = sorted(req_lower & forb_lower)
        if overlap:
            issues.append(
                GoldenValidationIssue(
                    case_id=case.case_id,
                    check_name="fact_claim_conflict",
                    message=(
                        f"Identical text in required_facts and forbidden_claims: "
                        f"{overlap}"
                    ),
                )
            )

        # 3b. Live corpus citation anchor grounding
        for anchor_idx, anchor in enumerate(case.expected_citations):
            citations_checked += 1
            if not any(anchor.matches_chunk(chunk) for chunk in chunks):
                issues.append(
                    GoldenValidationIssue(
                        case_id=case.case_id,
                        check_name="corpus_citation",
                        message=(
                            f"Citation anchor #{anchor_idx} for '{anchor.source_file}' "
                            f"with snippets {anchor.required_text_snippets!r} matched "
                            "0 chunks in the parsed corpus."
                        ),
                    )
                )

        # 3c. Live read-only SQL validation & execution
        if case.sql_ground_truth is not None:
            sql_verified += 1
            gt = case.sql_ground_truth
            try:
                validation = validate_read_only_sql(gt.reference_sql)
            except SqlSafetyError as exc:
                issues.append(
                    GoldenValidationIssue(
                        case_id=case.case_id,
                        check_name="sql_safety",
                        message=f"reference_sql failed safety validation: {exc}",
                    )
                )
                continue

            missing_tables = sorted(
                set(gt.expected_tables) - set(validation.referenced_tables)
            )
            if missing_tables:
                issues.append(
                    GoldenValidationIssue(
                        case_id=case.case_id,
                        check_name="sql_tables",
                        message=(
                            f"reference_sql did not reference expected tables: "
                            f"{missing_tables}"
                        ),
                    )
                )

            try:
                result = warehouse.execute_read_only(gt.reference_sql)
            except Exception as exc:
                issues.append(
                    GoldenValidationIssue(
                        case_id=case.case_id,
                        check_name="sql_execution",
                        message=f"reference_sql execution failed: {exc}",
                    )
                )
                continue

            if (
                gt.expected_row_count is not None
                and result.row_count != gt.expected_row_count
            ):
                issues.append(
                    GoldenValidationIssue(
                        case_id=case.case_id,
                        check_name="sql_row_count",
                        message=(
                            f"Expected {gt.expected_row_count} rows, "
                            f"got {result.row_count}."
                        ),
                    )
                )

            serialized_rows = json.dumps(result.rows, default=str).lower()
            for expected_val in gt.expected_values:
                if expected_val.lower() not in serialized_rows:
                    issues.append(
                        GoldenValidationIssue(
                            case_id=case.case_id,
                            check_name="sql_expected_value",
                            message=(
                                f"Expected value {expected_val!r} not found in "
                                f"live SQL result rows."
                            ),
                        )
                    )

    return GoldenDatasetReport(
        dataset_version=dataset.version,
        total_cases=total_cases,
        counts_by_category={
            cat.value: category_counts.get(cat.value, 0) for cat in CATEGORY_ORDER
        },
        counts_by_split={
            sp.value: split_counts.get(sp.value, 0) for sp in SPLIT_ORDER
        },
        counts_by_difficulty={
            diff.value: difficulty_counts.get(diff.value, 0)
            for diff in DIFFICULTY_ORDER
        },
        counts_by_behavior={
            beh.value: behavior_counts.get(beh.value, 0) for beh in BEHAVIOR_ORDER
        },
        counts_by_tool={
            tool.value: tool_counts.get(tool.value, 0) for tool in TOOL_ORDER
        },
        corpus_citations_checked=citations_checked,
        sql_queries_verified=sql_verified,
        issues=tuple(issues),
    )


def format_golden_report_markdown(
    dataset: GoldenDataset,
    report: GoldenDatasetReport,
) -> str:
    """Format a scannable Markdown coverage & grounding report for CLI and README."""
    status_label = "PASSED" if report.is_valid else f"FAILED ({len(report.issues)})"
    lines: list[str] = [
        f"# Golden Evaluation Dataset Report (v{report.dataset_version}) — "
        f"{status_label}",
        "",
        f"- **Total Cases:** {report.total_cases} "
        f"(`dev`: {report.counts_by_split['dev']} | "
        f"`holdout`: {report.counts_by_split['holdout']})",
        f"- **Live Corpus Citations Verified:** {report.corpus_citations_checked}",
        f"- **Live SQL Ground-Truth Queries Verified:** {report.sql_queries_verified}",
        f"- **Validation Issues:** {len(report.issues)}",
        "",
        "## Stratified Coverage (Category x Split)",
        "",
        "| Category | Dev | Holdout | Total |",
        "| :--- | ---: | ---: | ---: |",
    ]

    for cat in CATEGORY_ORDER:
        dev_n = sum(
            1
            for case in dataset.cases
            if case.category == cat and case.split == EvalSplit.DEV
        )
        holdout_n = sum(
            1
            for case in dataset.cases
            if case.category == cat and case.split == EvalSplit.HOLDOUT
        )
        lines.append(f"| `{cat.value}` | {dev_n} | {holdout_n} | {dev_n + holdout_n} |")

    lines.extend(
        [
            "",
            "## Expected Behavior & Tool Coverage",
            "",
            "| Expected Behavior | Cases | Share |",
            "| :--- | ---: | ---: |",
        ]
    )
    for beh in BEHAVIOR_ORDER:
        count = report.counts_by_behavior[beh.value]
        pct = 100.0 * count / report.total_cases
        lines.append(f"| `{beh.value}` | {count} | {pct:.1f}% |")

    lines.extend(
        [
            "",
            "| Expected Tool | Cases Requiring Tool |",
            "| :--- | ---: |",
        ]
    )
    for tool in TOOL_ORDER:
        lines.append(f"| `{tool.value}` | {report.counts_by_tool[tool.value]} |")

    if report.issues:
        lines.extend(["", "## Validation Issues", ""])
        for issue in report.issues:
            lines.append(
                f"- **[{issue.case_id}] `{issue.check_name}`:** {issue.message}"
            )

    return "\n".join(lines) + "\n"
