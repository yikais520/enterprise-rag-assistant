"""Run the Week 14 development benchmark on the fixed Week 13 fixtures."""

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import closing

from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
from enterprise_rag_assistant.agent_eval import score_trace, summarize_traces
from enterprise_rag_assistant.corpus_generator import (
    DEFAULT_RAW_DIR,
    MARKDOWN_FILENAME,
    PDF_FILENAME,
)
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.golden_dataset import (
    filter_golden_cases,
    load_golden_dataset,
)
from enterprise_rag_assistant.llm import OfflineRuleAgentLLM
from enterprise_rag_assistant.models import EvalSplit, RetrievalMethod
from enterprise_rag_assistant.rerankers import LexicalCrossEncoderReranker
from enterprise_rag_assistant.retrieval_eval import build_retrieval_suite, ingest_corpus
from enterprise_rag_assistant.sql_engine import SQLiteWarehouseExecutor
from enterprise_rag_assistant.store import InMemoryChunkStore


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", help="Inspect a single development case, e.g. GOLD-030"
    )
    parser.add_argument("--k", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--json", action="store_true", help="Include all case scores")
    args = parser.parse_args(argv)
    dataset = load_golden_dataset()
    cases = filter_golden_cases(dataset, split=EvalSplit.DEV)
    if args.case is not None:
        cases = tuple(case for case in cases if case.case_id == args.case)
        if not cases:
            parser.error("Choose a valid development case ID")

    llm = OfflineRuleAgentLLM()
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
    scores = []
    fallbacks: list[str] = []
    with closing(SQLiteWarehouseExecutor()) as warehouse:
        agent = BoundedEnterpriseAgent(
            llm=llm,
            warehouse=warehouse,
            retriever=retrievers[RetrievalMethod.HYBRID_RERANK],
        )
        for case in cases:
            # The agent gets only the question. Grading happens after the run.
            response = agent.run(case.query)
            scores.append(score_trace(case, response, chunks, k=args.k))
            if response.fallback_used:
                fallbacks.append(case.case_id)
    summary = summarize_traces(scores)
    if args.json:
        report = {
            "dataset": dataset.version,
            "split": "dev",
            "model": llm.model_name,
            "fallback_cases": fallbacks,
            "k": args.k,
            "summary": summary,
            "scores": [s.model_dump() for s in scores],
        }
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
