"""CLI entry points: `rag-benchmark`, `rag-eval`, and `rag-search`."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from enterprise_rag_assistant.benchmark import (
    format_benchmark_markdown,
    run_benchmark_suite,
)
from enterprise_rag_assistant.chunkers import SemanticChunker
from enterprise_rag_assistant.config import RagSettings
from enterprise_rag_assistant.corpus_generator import (
    DEFAULT_RAW_DIR,
    MARKDOWN_FILENAME,
    PDF_FILENAME,
    generate_all_corpus_files,
)
from enterprise_rag_assistant.embeddings import (
    Embedder,
    GeminiEmbedder,
    LocalLexicalEmbedder,
)
from enterprise_rag_assistant.models import (
    RetrievalMethod,
    SearchFilters,
    SearchQuery,
)
from enterprise_rag_assistant.parsers import LayoutAwarePdfParser
from enterprise_rag_assistant.rerankers import (
    LexicalCrossEncoderReranker,
    LocalCrossEncoderReranker,
    Reranker,
)
from enterprise_rag_assistant.retrieval_eval import (
    build_default_eval_cases,
    build_retrieval_suite,
    format_category_breakdown_markdown,
    format_eval_summary_markdown,
    format_rank_diagnostics,
    ingest_corpus,
    run_retrieval_eval,
)
from enterprise_rag_assistant.store import (
    ChunkStore,
    InMemoryChunkStore,
    PostgresChunkStore,
)

logger = logging.getLogger(__name__)


def _ensure_corpus(raw_dir: Path, *, regenerate: bool) -> tuple[Path, Path]:
    pdf_path = raw_dir / PDF_FILENAME
    md_path = raw_dir / MARKDOWN_FILENAME
    if regenerate or not pdf_path.exists() or not md_path.exists():
        generate_all_corpus_files(raw_dir)
    return pdf_path, md_path


def _resolve_embedder(
    *, live_gemini: bool, settings: RagSettings
) -> Embedder | None:
    if not live_gemini:
        return LocalLexicalEmbedder(dimensions=settings.embedding_dimensions)
    if settings.gemini_api_key is None or not (
        settings.gemini_api_key.get_secret_value().strip()
    ):
        logger.error("RAG_GEMINI_API_KEY is required when --live-gemini is set.")
        return None
    return GeminiEmbedder(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        output_dimensionality=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        base_url=settings.gemini_api_base_url,
        timeout_seconds=settings.http_timeout_seconds,
    )


def _resolve_reranker(*, live_reranker: bool, settings: RagSettings) -> Reranker:
    if live_reranker:
        return LocalCrossEncoderReranker(
            model_name=settings.reranker_model,
            batch_size=settings.reranker_batch_size,
        )
    return LexicalCrossEncoderReranker()


@contextmanager
def _open_store(
    *, use_pgvector: bool, settings: RagSettings
) -> Iterator[ChunkStore | None]:
    if not use_pgvector:
        yield InMemoryChunkStore()
        return

    if settings.database_url is None or not (
        settings.database_url.get_secret_value().strip()
    ):
        logger.error("RAG_DATABASE_URL is required when --pgvector is set.")
        yield None
        return

    with PostgresChunkStore(
        settings.database_url.get_secret_value(),
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
    ) as pg_store:
        pg_store.initialize_schema()
        yield pg_store


def build_parser() -> argparse.ArgumentParser:
    """Construct the Week 9 `rag-benchmark` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag-benchmark",
        description="Compare naive, layout-aware, and semantic chunking trade-offs.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing (or to generate) raw corpus files.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the synthetic PDF and Markdown corpus before benchmarking.",
    )
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Use live Gemini API embeddings (requires RAG_GEMINI_API_KEY in .env).",
    )
    parser.add_argument(
        "--show-transitions",
        action="store_true",
        help="Also display Section 3 semantic similarity transitions on the PDF.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Week 9 parsing & chunking benchmark CLI."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    pdf_path, md_path = _ensure_corpus(args.raw_dir, regenerate=args.regenerate)

    settings = RagSettings()
    embedder = _resolve_embedder(live_gemini=args.live_gemini, settings=settings)
    if embedder is None:
        return 2

    rows = run_benchmark_suite(pdf_path, md_path, embedder=embedder)
    sys.stdout.write(f"\nEmbedder: {embedder.model_name}\n\n")
    sys.stdout.write(format_benchmark_markdown(rows) + "\n")

    if args.show_transitions:
        doc = LayoutAwarePdfParser().parse(pdf_path)
        chunker = SemanticChunker(embedder=embedder, breakpoint_mode="local_valley")
        transitions = chunker.inspect_transitions(doc, section_filter="3. Operational")
        sys.stdout.write("\nSection 3 Semantic Transitions (local_valley mode):\n")
        for t in transitions:
            marker = " <-- SPLIT" if t.is_breakpoint else ""
            sys.stdout.write(
                f"  sim={t.cosine_similarity:.3f} | "
                f"{t.left_preview[:30]}... -> {t.right_preview[:30]}...{marker}\n"
            )
    return 0


def build_eval_parser() -> argparse.ArgumentParser:
    """Construct the Week 10 `rag-eval` retrieval benchmark CLI parser."""
    parser = argparse.ArgumentParser(
        prog="rag-eval",
        description=(
            "Evaluate BM25, Dense, Hybrid RRF, and Hybrid + Cross-Encoder Rerank "
            "retrieval precision, recall, MRR, and NDCG@k."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing (or to generate) raw corpus files.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the synthetic PDF and Markdown corpus before indexing.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Cutoff k for Hit@k, Recall@k, Precision@k, and NDCG@k (default: 3).",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=15,
        help="Stage-1 candidate pool size passed to RRF / Reranker (default: 15).",
    )
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Use live Gemini embeddings (requires RAG_GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--live-reranker",
        action="store_true",
        help="Use local ONNX cross-encoder reranker via fastembed.",
    )
    parser.add_argument(
        "--pgvector",
        action="store_true",
        help="Index and query via PostgreSQL + pgvector (requires RAG_DATABASE_URL).",
    )
    parser.add_argument(
        "--show-diagnostics",
        action="store_true",
        help="Print per-query first-relevant rank table across all 4 methods.",
    )
    return parser


def eval_main(argv: Sequence[str] | None = None) -> int:
    """Run the Week 10 retrieval evaluation harness CLI (`rag-eval`)."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = build_eval_parser().parse_args(argv)
    pdf_path, md_path = _ensure_corpus(args.raw_dir, regenerate=args.regenerate)

    settings = RagSettings()
    embedder = _resolve_embedder(live_gemini=args.live_gemini, settings=settings)
    if embedder is None:
        return 2
    reranker = _resolve_reranker(live_reranker=args.live_reranker, settings=settings)

    with _open_store(use_pgvector=args.pgvector, settings=settings) as store:
        if store is None:
            return 2
        if args.pgvector:
            store.clear()

        chunks = ingest_corpus(pdf_path, md_path, embedder=embedder, store=store)
        retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)
        cases = build_default_eval_cases()
        report = run_retrieval_eval(
            retrievers,
            cases,
            chunks,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            embedder_name=embedder.model_name,
            reranker_name=reranker.model_name,
            store_backend=type(store).__name__,
        )

    sys.stdout.write(
        f"\nStore: {report.store_backend} ({report.corpus_chunk_count} chunks) | "
        f"Embedder: {report.embedder_name} | Reranker: {report.reranker_name}\n"
        f"Eval Config: {len(cases)} queries, top_k={report.k}, "
        f"candidate_k={report.candidate_k}\n\n"
    )
    sys.stdout.write(format_eval_summary_markdown(report.summaries) + "\n\n")
    sys.stdout.write(
        format_category_breakdown_markdown(report.per_query_results, k=report.k) + "\n"
    )
    if args.show_diagnostics:
        sys.stdout.write("\nPer-Query First Relevant Rank:\n\n")
        sys.stdout.write(format_rank_diagnostics(report.per_query_results) + "\n")
    return 0


def build_search_parser() -> argparse.ArgumentParser:
    """Construct the Week 10 `rag-search` interactive query CLI parser."""
    parser = argparse.ArgumentParser(
        prog="rag-search",
        description="Run a cited retrieval query with full per-stage score traces.",
    )
    parser.add_argument("query", help="Natural-language or exact-code search query.")
    parser.add_argument(
        "--method",
        choices=[m.value for m in RetrievalMethod],
        default=RetrievalMethod.HYBRID_RERANK.value,
        help="Retrieval pipeline to execute (default: hybrid_rerank).",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Results to display.")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=15,
        help="Stage-1 candidate pool size (default: 15).",
    )
    parser.add_argument(
        "--source-file",
        action="append",
        default=[],
        help="Filter to specific source filename (repeatable).",
    )
    parser.add_argument(
        "--has-table",
        choices=["true", "false"],
        default=None,
        help="Optional filter for table-bearing chunks.",
    )
    parser.add_argument(
        "--section-prefix",
        default=None,
        help="Case-insensitive substring filter on section breadcrumb.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing (or to generate) raw corpus files.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate raw corpus files before indexing.",
    )
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Use live Gemini embeddings (requires RAG_GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--live-reranker",
        action="store_true",
        help="Use local ONNX cross-encoder reranker via fastembed.",
    )
    parser.add_argument(
        "--pgvector",
        action="store_true",
        help="Use PostgreSQL + pgvector backend (requires RAG_DATABASE_URL).",
    )
    return parser


def search_main(argv: Sequence[str] | None = None) -> int:
    """Run an ad-hoc cited retrieval query with stage-score diagnostics."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = build_search_parser().parse_args(argv)
    pdf_path, md_path = _ensure_corpus(args.raw_dir, regenerate=args.regenerate)

    settings = RagSettings()
    embedder = _resolve_embedder(live_gemini=args.live_gemini, settings=settings)
    if embedder is None:
        return 2
    reranker = _resolve_reranker(live_reranker=args.live_reranker, settings=settings)

    has_table: bool | None = None
    if args.has_table == "true":
        has_table = True
    elif args.has_table == "false":
        has_table = False

    method = RetrievalMethod(args.method)
    search_query = SearchQuery(
        text=args.query,
        top_k=args.top_k,
        candidate_k=max(args.candidate_k, args.top_k),
        method=method,
        filters=SearchFilters(
            source_files=tuple(args.source_file),
            has_table=has_table,
            section_prefix=args.section_prefix,
        ),
    )

    with _open_store(use_pgvector=args.pgvector, settings=settings) as store:
        if store is None:
            return 2
        if not args.pgvector or store.count() == 0:
            ingest_corpus(pdf_path, md_path, embedder=embedder, store=store)
        retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)
        response = retrievers[method].retrieve(search_query)

    sys.stdout.write(
        f"\nQuery: {response.query}\n"
        f"Method: {response.method.value} | "
        f"Candidates: {response.total_candidates_considered} | "
        f"Latency: {response.latency_ms:.2f} ms\n\n"
    )
    if not response.results:
        sys.stdout.write("No matching chunks found.\n")
        return 0

    for hit in response.results:
        st = hit.stage_scores
        trace_parts: list[str] = []
        if st.bm25_rank is not None:
            trace_parts.append(f"bm25=#{st.bm25_rank}({st.bm25_score})")
        if st.dense_rank is not None:
            trace_parts.append(f"dense=#{st.dense_rank}({st.dense_score})")
        if st.rrf_score is not None:
            trace_parts.append(f"rrf={st.rrf_score}")
        if st.rerank_score is not None:
            trace_parts.append(f"rerank={st.rerank_score}")
        trace = ", ".join(trace_parts)
        preview = " ".join(hit.chunk.text.split())[:220]
        sys.stdout.write(
            f"#{hit.rank} score={hit.score:.4f} {hit.citation}\n"
            f"   stages: {trace}\n"
            f"   text:   {preview}...\n\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
