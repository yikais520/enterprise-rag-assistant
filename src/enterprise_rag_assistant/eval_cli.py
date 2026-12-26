"""Run the Week 14 development benchmark on the fixed Week 13 fixtures."""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from contextlib import closing

from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
from enterprise_rag_assistant.agent_eval import score_trace, summarize_traces
from enterprise_rag_assistant.answer_judge import (
    RUBRIC_VERSION,
    AnswerGrade,
    grade_answer,
    summarize_grades,
)
from enterprise_rag_assistant.config import RagSettings
from enterprise_rag_assistant.corpus_generator import (
    DEFAULT_RAW_DIR,
    MARKDOWN_FILENAME,
    PDF_FILENAME,
)
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.eval_gate import gate_failures, grade_extracts
from enterprise_rag_assistant.golden_dataset import (
    filter_golden_cases,
    load_golden_dataset,
)
from enterprise_rag_assistant.guardrails import Role
from enterprise_rag_assistant.llm import (
    GeminiToolLLM,
    OfflineRuleAgentLLM,
    ToolCallingLLM,
)
from enterprise_rag_assistant.models import DocumentChunk, EvalSplit, RetrievalMethod
from enterprise_rag_assistant.rerankers import LexicalCrossEncoderReranker
from enterprise_rag_assistant.retrieval_eval import build_retrieval_suite, ingest_corpus
from enterprise_rag_assistant.sql_engine import SQLiteWarehouseExecutor
from enterprise_rag_assistant.store import InMemoryChunkStore
from enterprise_rag_assistant.tracking import publish, save_report


def build_eval_agent(
    llm: ToolCallingLLM,
    warehouse: SQLiteWarehouseExecutor,
    *,
    account_retry_llm: ToolCallingLLM | None = None,
) -> tuple[BoundedEnterpriseAgent, list[DocumentChunk]]:
    """Use the same lexical retrieval and seeded warehouse across experiments."""
    store = InMemoryChunkStore()
    embedder = LocalLexicalEmbedder()
    chunks = ingest_corpus(
        DEFAULT_RAW_DIR / PDF_FILENAME,
        DEFAULT_RAW_DIR / MARKDOWN_FILENAME,
        embedder=embedder,
        store=store,
    )
    retrievers = build_retrieval_suite(
        store, embedder=embedder, reranker=LexicalCrossEncoderReranker()
    )
    agent = BoundedEnterpriseAgent(
        llm=llm,
        account_retry_llm=account_retry_llm,
        role=Role.ANALYST,
        warehouse=warehouse,
        retriever=retrievers[RetrievalMethod.HYBRID_RERANK],
    )
    return agent, chunks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", help="Inspect a single development case, e.g. GOLD-030"
    )
    parser.add_argument("--k", type=int, default=3, choices=range(1, 11))
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Require full dev recall@3, faithfulness and account checks",
    )
    parser.add_argument("--json", action="store_true", help="Include all case scores")
    parser.add_argument("--save", action="store_true", help="Save a local run report")
    parser.add_argument("--mlflow", metavar="URI", help="Save and log to MLflow HTTP")
    parser.add_argument(
        "--full-snippets",
        action="store_true",
        help="Display uncut excerpts in the offline agent",
    )
    parser.add_argument(
        "--live-judge",
        action="store_true",
        help="Send two grading requests per development case to Gemini",
    )
    parser.add_argument("--judge-model", help="Override the configured judge model")
    parser.add_argument(
        "--live-agent",
        action="store_true",
        help="Use Gemini for generation with offline retrieval and SQL fixtures",
    )
    args = parser.parse_args(argv)
    if args.gate and (args.case is not None or args.k != 3):
        parser.error("--gate requires all development cases at k=3")
    if args.gate and args.live_agent and not args.live_judge:
        parser.error("--gate with a live agent requires --live-judge")
    if args.judge_model and not args.live_judge:
        parser.error("--judge-model requires --live-judge")
    if args.full_snippets and args.live_agent:
        parser.error("--full-snippets only applies to the offline agent")

    started_ms = time.time_ns() // 1_000_000
    dataset = load_golden_dataset()
    cases = filter_golden_cases(dataset, split=EvalSplit.DEV)
    if args.case is not None:
        cases = tuple(case for case in cases if case.case_id == args.case)
        if not cases:
            parser.error("Choose a valid development case ID")

    llm: ToolCallingLLM = OfflineRuleAgentLLM(full_snippets=args.full_snippets)
    account_retry_llm = None
    judge = None
    if args.live_judge or args.live_agent:
        settings = RagSettings()
        if not settings.gemini_api_key:
            parser.error("Live evaluation requires RAG_GEMINI_API_KEY")
        if args.live_judge:
            judge = GeminiToolLLM(
                api_key=settings.gemini_api_key,
                model=args.judge_model or settings.llm_model,
                base_url=settings.gemini_api_base_url,
                timeout_seconds=settings.http_timeout_seconds,
            )
        if args.live_agent:
            llm = GeminiToolLLM(
                api_key=settings.gemini_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                base_url=settings.gemini_api_base_url,
                timeout_seconds=settings.http_timeout_seconds,
            )
            account_retry_llm = llm.retry_client(settings.account_retry_model)
    scores = []
    grades: list[AnswerGrade] = []
    fallbacks: list[str] = []
    with closing(SQLiteWarehouseExecutor()) as warehouse:
        agent, chunks = build_eval_agent(
            llm, warehouse, account_retry_llm=account_retry_llm
        )
        for case in cases:
            # The agent gets only the question. Grading happens after the run.
            response = agent.run(case.query)
            scores.append(score_trace(case, response, chunks, k=args.k))
            if response.fallback_used:
                fallbacks.append(case.case_id)
            if judge:
                grades.append(grade_answer(case, response, judge))
            elif args.gate:
                grades.append(grade_extracts(case, response))

    summary = summarize_traces(scores)
    if judge or args.gate:
        summary.update(summarize_grades(grades))
    failures = gate_failures(cases, scores, grades, summary) if args.gate else []
    status = int(bool(failures) or any(g.errors for g in grades))
    rubric = RUBRIC_VERSION if judge else ("offline-extracts-v1" if args.gate else None)
    if args.gate:
        for failure in failures:
            sys.stderr.write(f"Gate failed | {failure}\n")
    if args.json or args.save or args.mlflow:
        fingerprint = hashlib.sha256(
            "\n".join(c.model_dump_json() for c in cases).encode()
        ).hexdigest()
        report = {
            "started_ms": started_ms,
            "ended_ms": time.time_ns() // 1_000_000,
            "dev_fingerprint": fingerprint,
            "case": args.case or "all-dev",
            "snippets": "n/a"
            if args.live_agent
            else ("full" if args.full_snippets else "180"),
            "retriever": "hybrid_rerank_lexical",
            "dataset": dataset.version,
            "split": "dev",
            "model": llm.model_name,
            "account_retry_model": account_retry_llm.model_name
            if account_retry_llm
            else None,
            "fallback_cases": fallbacks,
            "judge_model": judge.model_name if judge else None,
            "rubric": rubric,
            "gate": {"passed": not failures, "failures": failures}
            if args.gate
            else None,
            "grades": [g.model_dump() for g in grades],
            "k": args.k,
            "summary": summary,
            "scores": [s.model_dump() for s in scores],
        }
        if args.save or args.mlflow:
            path = save_report(report)
            sys.stderr.write(f"Saved {path}\n")
            if args.mlflow:
                status = max(status, publish(path, args.mlflow))
        if args.json:
            sys.stdout.write(json.dumps(report, indent=2) + "\n")
            return status

    recall = summary["mean_recall_at_k"]
    value = "N/A" if recall is None else f"{recall:.1%}"
    sys.stdout.write(
        f"{llm.model_name} | dev v{dataset.version} | {len(scores)} questions\n"
        f"Exact tool sets: {summary['exact_tool_sets']}/{len(scores)}\n"
        f"Cases with tool errors: {summary['cases_with_tool_errors']}\n"
        f"Fallbacks: {len(fallbacks)}\n"
        f"Mean evidence recall@{args.k}: {value} "
        f"({summary['retrieval_cases']} applicable questions)\n"
    )
    if args.gate:
        if not judge:
            rate = summary["faithfulness"]
            formatted = "N/A" if rate is None else f"{rate:.1%}"
            sys.stdout.write(
                f"Extractive faithfulness: {formatted} "
                f"({summary['checkable_answers']} checkable answers)\n"
            )
        sys.stdout.write(f"Evaluation gate: {'FAIL' if failures else 'PASS'}\n")
    if summary["account_retries"]:
        sys.stdout.write(
            f"Account retries completed: {summary['account_retries_completed']}/"
            f"{summary['account_retries']}\n"
        )
    if summary["account_scope_cases"]:
        sys.stdout.write(
            f"Account scope checks: {summary['account_scope_passes']}/"
            f"{summary['account_scope_cases']}\n"
        )
    if args.case:
        stages = " | ".join(
            f"{name} {ms:.3f}" for name, ms in response.stage_ms.items()
        )
        sys.stdout.write(
            f"Agent time (ms) | {stages} | total {response.total_latency_ms:.3f}\n"
        )
    else:
        sys.stdout.write(
            f"Agent time (ms) | p50 {summary['agent_p50_ms']:.3f} "
            f"| p95 {summary['agent_p95_ms']:.3f}\n"
        )
    if args.case and response.usage is not None:
        sys.stdout.write(response.usage.describe() + "\n")
    else:
        cost = summary["mean_agent_cost_usd"]
        price = "unknown" if cost is None else f"${cost:.8f}"
        sys.stdout.write(
            f"Estimated agent cost/query {price} "
            f"({summary['priced_cases']}/{len(scores)} priced)\n"
        )
        if args.live_agent:
            cached = summary["cached_input_tokens"]
            count_label = "unknown" if cached is None else str(cached)
            savings = summary["estimated_cache_savings_usd"]
            saved = "unknown" if savings is None else f"${savings:.8f}"
            sys.stdout.write(
                f"Run total | cached input tokens {count_label}"
                f" | estimated cache savings {saved}\n"
            )
    if summary["policy_phrases"]:
        sys.stdout.write(
            f"Policy phrases: {summary['policy_phrases']} expected, "
            f"{summary['phrases_in_evidence']} in evidence, "
            f"{summary['phrases_in_answer']} in answers\n"
        )
    if judge:
        sys.stdout.write(f"Judge: {judge.model_name} | rubric {RUBRIC_VERSION}\n")
        for metric, count in (
            ("faithfulness", "checkable_answers"),
            ("relevance", "task_grades"),
            ("completeness", "task_grades"),
        ):
            rate = summary[metric]
            formatted = f"{rate:.1%}" if rate is not None else "N/A"
            sys.stdout.write(f"{metric}: {formatted} (n={summary[count]})\n")
        sys.stdout.write(f"No claims: {summary['no_claims']}\n")
        for grade in grades:
            if grade.errors:
                sys.stdout.write(f"{grade.case_id} ungraded checks: {grade.errors}\n")
    if args.case:
        score = scores[0]
        sys.stdout.write(
            f"\n{case.case_id} | {case.query}\n"
            f"Missing tools: {', '.join(score.missing_tools) or 'none'}\n"
            f"Extra tools: {', '.join(score.extra_tools) or 'none'}\n"
            f"Stop: {response.stop_reason.value}\n"
            f"\nActual answer:\n{response.answer}\n"
            f"\nReference answer:\n{case.reference_answer}\n"
        )
        if grades:
            grade = grades[0]
            if grade.support:
                sys.stdout.write(f"Evidence check: {grade.support.reason}\n")
            if grade.task:
                sys.stdout.write(f"Task check: {grade.task.reason}\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
