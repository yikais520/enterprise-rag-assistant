"""Blind grading exercise using three answers to development case GOLD-005."""

import argparse
import sys
from collections.abc import Sequence
from contextlib import closing
from itertools import product

from enterprise_rag_assistant.agent_eval import score_trace
from enterprise_rag_assistant.answer_judge import (
    RUBRIC_VERSION,
    AnswerGrade,
    grade_answer,
)
from enterprise_rag_assistant.config import RagSettings
from enterprise_rag_assistant.eval_cli import build_eval_agent
from enterprise_rag_assistant.golden_dataset import (
    filter_golden_cases,
    load_golden_dataset,
)
from enterprise_rag_assistant.llm import GeminiToolLLM, OfflineRuleAgentLLM
from enterprise_rag_assistant.models import EvalSplit
from enterprise_rag_assistant.sql_engine import SQLiteWarehouseExecutor

FIRST = (
    "A discretionary retention credit in the last 90 calendar days blocks another, "
    "regardless of churn score."
)
SECOND = (
    " For an active equipment installment balance {} overdue, resolve arrears "
    "through Financial Care before applying a promo."
)
ANSWERS = {
    "A": FIRST,
    "B": FIRST + SECOND.format("45 days or more"),
    "C": FIRST + SECOND.format("over 45 days"),
}
DIMENSIONS = ("support", "relevance", "completeness")


def verdicts(grade: AnswerGrade) -> str:
    """These answers all make claims. A no-claims verdict is a distinct mismatch."""
    support = {"supported": "Y", "unsupported": "N", "no_claims": "-"}
    result = support[grade.support.verdict] if grade.support else "?"
    if grade.task is None:
        return result + "??"
    return (
        result
        + ("Y" if grade.task.relevant else "N")
        + ("Y" if grade.task.complete else "N")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels",
        nargs=3,
        type=str.upper,
        metavar=("A", "B", "C"),
        choices=["".join(chars) for chars in product("YN", repeat=3)],
        help="Three Y/N letters per answer for support, relevance and completeness",
    )
    parser.add_argument(
        "--live-judge", action="store_true", help="Send 6 Gemini requests"
    )
    args = parser.parse_args(argv)
    judge = None
    if args.live_judge:
        if not args.labels:
            parser.error("Record --labels before requesting judge predictions")
        settings = RagSettings()
        if not settings.gemini_api_key:
            parser.error("Live calibration requires RAG_GEMINI_API_KEY")
        judge = GeminiToolLLM(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            base_url=settings.gemini_api_base_url,
            timeout_seconds=settings.http_timeout_seconds,
        )

    dev = filter_golden_cases(load_golden_dataset(), split=EvalSplit.DEV)
    case = next(c for c in dev if c.case_id == "GOLD-005")
    with closing(SQLiteWarehouseExecutor()) as warehouse:
        agent, chunks = build_eval_agent(OfflineRuleAgentLLM(), warehouse)
        response = agent.run(case.query)
    if score_trace(case, response, chunks).recall_at_k != 1:
        parser.error("GOLD-005 evidence changed. Inspect retrieval before grading.")

    sys.stdout.write(
        f"{case.case_id} | {case.query}\nPolicy key: {case.reference_answer}\n"
    )
    if judge:
        sys.stdout.write(f"Judge: {judge.model_name} | rubric {RUBRIC_VERSION}\n")
    sys.stdout.write("Grade support / relevance / completeness in order (Y or N).\n")
    predictions: list[str] = []
    for i, (name, answer) in enumerate(ANSWERS.items()):
        sys.stdout.write(f"\n{name}. {answer}\n")
        if not args.labels:
            continue
        candidate = response.model_copy(update={"answer": answer})
        score = score_trace(case, candidate, chunks)
        sys.stdout.write(
            f"Human: {args.labels[i]} | literal phrases: "
            f"{score.phrases_in_answer}/{score.policy_phrases}\n"
        )
        if judge:
            grade = grade_answer(case, candidate, judge)
            predictions.append(verdicts(grade))
            sys.stdout.write(f"Judge: {predictions[-1]}\n")
            for check in (grade.support, grade.task):
                if check:
                    sys.stdout.write(f"  {check.reason}\n")
            for error in grade.errors:
                sys.stdout.write(f"  {error}\n")

    if predictions:
        for i, dimension in enumerate(DIMENSIONS):
            pairs = [
                (h[i], p[i]) for h, p in zip(args.labels, predictions, strict=True)
            ]
            valid = [(h, p) for h, p in pairs if p != "?"]
            sys.stdout.write(
                f"{dimension}: {sum(h == p for h, p in valid)}/{len(valid)} agree, "
                f"{valid.count(('N', 'Y'))} false passes, "
                f"{valid.count(('Y', 'N'))} false failures, "
                f"{sum(p == '-' for _, p in valid)} no claims, "
                f"{len(pairs) - len(valid)} missing\n"
            )
    return int(any("?" in p for p in predictions))


if __name__ == "__main__":
    raise SystemExit(main())
