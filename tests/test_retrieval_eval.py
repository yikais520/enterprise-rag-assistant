"""Offline unit and end-to-end tests for the Week 10 retrieval eval harness & CLI."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from enterprise_rag_assistant.cli import eval_main, search_main
from enterprise_rag_assistant.corpus_generator import generate_all_corpus_files
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.models import (
    QueryCategory,
    RetrievalEvalCase,
    RetrievalMethod,
)
from enterprise_rag_assistant.rerankers import LexicalCrossEncoderReranker
from enterprise_rag_assistant.retrieval_eval import (
    CATEGORY_ORDER,
    METHOD_ORDER,
    build_default_eval_cases,
    build_retrieval_suite,
    compute_ndcg_at_k,
    format_category_breakdown_markdown,
    format_eval_summary_markdown,
    format_rank_diagnostics,
    ingest_corpus,
    run_retrieval_eval,
)
from enterprise_rag_assistant.store import InMemoryChunkStore


def test_compute_ndcg_at_k_exact_math() -> None:
    # Single relevant item at Rank 1 -> NDCG = 1.0
    assert compute_ndcg_at_k([1, 0, 0], total_relevant=1, k=3) == pytest.approx(1.0)
    # Single relevant item at Rank 2 -> DCG = 1/log2(3), IDCG = 1.0
    assert compute_ndcg_at_k([0, 1, 0], total_relevant=1, k=3) == pytest.approx(
        1.0 / math.log2(3)
    )
    # Two relevant items, both retrieved at Rank 1 and Rank 3
    expected = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    assert compute_ndcg_at_k([1, 0, 1], total_relevant=2, k=3) == pytest.approx(
        expected
    )
    # Zero relevant retrieved -> 0.0
    assert compute_ndcg_at_k([0, 0, 0], total_relevant=2, k=3) == 0.0
    assert compute_ndcg_at_k([1, 0], total_relevant=0, k=3) == 0.0


def test_default_eval_cases_cover_all_categories_and_match_corpus(
    tmp_path: Path,
) -> None:
    pdf_path, md_path = generate_all_corpus_files(tmp_path)
    embedder = LocalLexicalEmbedder(dimensions=256)
    store = InMemoryChunkStore()
    chunks = ingest_corpus(pdf_path, md_path, embedder=embedder, store=store)

    cases = build_default_eval_cases()
    assert len(cases) == 16
    assert {c.category for c in cases} == set(CATEGORY_ORDER)
    assert len({c.case_id for c in cases}) == len(cases)

    # Every ground-truth case must match at least one real chunk in the corpus
    for case in cases:
        matched = [c for c in chunks if case.matches_chunk(c)]
        assert matched, f"Eval case {case.case_id} matched 0 corpus chunks!"


def test_end_to_end_offline_retrieval_eval_and_formatters(tmp_path: Path) -> None:
    pdf_path, md_path = generate_all_corpus_files(tmp_path)
    embedder = LocalLexicalEmbedder(dimensions=256)
    reranker = LexicalCrossEncoderReranker()
    store = InMemoryChunkStore()

    chunks = ingest_corpus(pdf_path, md_path, embedder=embedder, store=store)
    retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)
    cases = build_default_eval_cases()

    report = run_retrieval_eval(
        retrievers,
        cases,
        chunks,
        top_k=3,
        candidate_k=15,
        embedder_name=embedder.model_name,
        reranker_name=reranker.model_name,
        store_backend="InMemoryChunkStore",
    )

    assert report.corpus_chunk_count == len(chunks)
    assert [s.method for s in report.summaries] == list(METHOD_ORDER)
    assert len(report.per_query_results) == len(cases) * len(METHOD_ORDER)

    # Even with offline lexical fallbacks, hybrid + rerank should achieve high Hit@3
    rerank_summary = next(
        s for s in report.summaries if s.method == RetrievalMethod.HYBRID_RERANK
    )
    assert rerank_summary.hit_rate_at_k >= 0.80
    assert rerank_summary.mrr >= 0.65

    summary_md = format_eval_summary_markdown(report.summaries)
    assert "| Retrieval Method | Hit@3 |" in summary_md
    assert "`hybrid_rerank`" in summary_md

    cat_md = format_category_breakdown_markdown(report.per_query_results, k=3)
    assert "`exact_code`" in cat_md
    assert "`policy_exception`" in cat_md

    diag_md = format_rank_diagnostics(report.per_query_results)
    assert "`code-01`" in diag_md
    assert "`exc-04`" in diag_md


def test_run_retrieval_eval_rejects_unmatched_case(tmp_path: Path) -> None:
    pdf_path, md_path = generate_all_corpus_files(tmp_path)
    embedder = LocalLexicalEmbedder(dimensions=128)
    reranker = LexicalCrossEncoderReranker()
    store = InMemoryChunkStore()

    chunks = ingest_corpus(pdf_path, md_path, embedder=embedder, store=store)
    retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)

    impossible_case = RetrievalEvalCase(
        case_id="bad-01",
        query="Nonexistent policy",
        category=QueryCategory.EXACT_CODE,
        expected_source_file="billing_escalation_sop.md",
        required_text_snippets=("DOES-NOT-EXIST-9999",),
    )
    with pytest.raises(ValueError, match="matched 0 chunks"):
        run_retrieval_eval(retrievers, [impossible_case], chunks)


def test_cli_eval_and_search_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_eval = eval_main(
        ["--raw-dir", str(tmp_path), "--top-k", "3", "--show-diagnostics"]
    )
    assert exit_eval == 0
    eval_out = capsys.readouterr().out
    assert "InMemoryChunkStore" in eval_out
    assert "`hybrid_rerank`" in eval_out
    assert "Per-Query First Relevant Rank:" in eval_out

    exit_search = search_main(
        [
            "RC-TRADE-VAL manager audit",
            "--raw-dir",
            str(tmp_path),
            "--source-file",
            "billing_escalation_sop.md",
            "--has-table",
            "true",
            "--top-k",
            "2",
        ]
    )
    assert exit_search == 0
    search_out = capsys.readouterr().out
    assert "Method: hybrid_rerank" in search_out
    assert "billing_escalation_sop.md" in search_out
    assert "rerank=" in search_out
