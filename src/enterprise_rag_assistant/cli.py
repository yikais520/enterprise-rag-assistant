"""CLI entry points for Enterprise RAG Assistant.

Includes `rag-benchmark`, `rag-eval`, `rag-search`, `rag-agent`, `rag-mcp`,
and `rag-golden`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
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
from enterprise_rag_assistant.golden_dataset import (
    DEFAULT_EVAL_DIR,
    format_golden_report_markdown,
    load_golden_dataset,
    parse_corpus_chunks,
    validate_golden_dataset,
)
from enterprise_rag_assistant.guardrails import Blocked, Role, audit_log, guarded_search
from enterprise_rag_assistant.llm import (
    GeminiToolLLM,
    OfflineRuleAgentLLM,
    ToolCallingLLM,
)
from enterprise_rag_assistant.mcp_server import (
    build_mcp_client_config,
    build_mcp_server,
)
from enterprise_rag_assistant.models import (
    AgentStopReason,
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
from enterprise_rag_assistant.sql_engine import (
    PostgresWarehouseExecutor,
    SQLiteWarehouseExecutor,
    WarehouseExecutor,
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


def _resolve_embedder(*, live_gemini: bool, settings: RagSettings) -> Embedder | None:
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


def _index_visible_sources(
    pdf_path: Path, md_path: Path, store: ChunkStore, embedder: Embedder, role: Role
) -> None:
    """A shared index might already contain only another role's documents."""
    missing = tuple(
        source
        for source in role.sources
        if store.count(SearchFilters(source_files=(source,))) == 0
    )
    if missing:
        ingest_corpus(
            pdf_path, md_path, embedder=embedder, store=store, sources=missing
        )


def search_main(argv: Sequence[str] | None = None) -> int:
    """Run an ad-hoc cited retrieval query with stage-score diagnostics."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    audit_log.setLevel(logging.INFO)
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
        _index_visible_sources(pdf_path, md_path, store, embedder, settings.role)
        retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)
        try:
            response = guarded_search(retrievers[method], search_query, settings.role)
        except Blocked:
            logger.warning("Search blocked by policy.")
            return 1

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


def _resolve_llm(*, live_gemini: bool, settings: RagSettings) -> ToolCallingLLM | None:
    if not live_gemini:
        return OfflineRuleAgentLLM()
    if settings.gemini_api_key is None or not (
        settings.gemini_api_key.get_secret_value().strip()
    ):
        logger.error("RAG_GEMINI_API_KEY is required when --live-gemini is set.")
        return None
    return GeminiToolLLM(
        api_key=settings.gemini_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.gemini_api_base_url,
        timeout_seconds=settings.http_timeout_seconds,
    )


@contextmanager
def _open_warehouse(
    *, use_postgres: bool, settings: RagSettings
) -> Iterator[WarehouseExecutor | None]:
    if not use_postgres:
        sqlite_wh = SQLiteWarehouseExecutor(max_rows=settings.sql_max_rows)
        try:
            yield sqlite_wh
        finally:
            sqlite_wh.close()
        return

    if settings.database_url is None or not (
        settings.database_url.get_secret_value().strip()
    ):
        logger.error("RAG_DATABASE_URL is required when --postgres is set.")
        yield None
        return

    with PostgresWarehouseExecutor(
        settings.database_url.get_secret_value(),
        max_rows=settings.sql_max_rows,
        statement_timeout_ms=settings.sql_statement_timeout_ms,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
    ) as pg_wh:
        pg_wh.initialize_and_seed()
        yield pg_wh


def build_agent_parser() -> argparse.ArgumentParser:
    """Construct the Week 11 `rag-agent` bounded tool-calling CLI parser."""
    parser = argparse.ArgumentParser(
        prog="rag-agent",
        description=(
            "Run the Week 11 bounded tool-calling agent combining Hybrid+Rerank "
            "policy RAG with safe read-only analytical warehouse SQL."
        ),
    )
    parser.add_argument("question", help="Analytical or policy question to answer.")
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
        "--max-iterations",
        type=int,
        default=5,
        help="Hard cap on agent reasoning/tool iterations (default: 5).",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=8,
        help="Hard cap on total tool calls per question (default: 8).",
    )
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Use live Gemini tool-calling LLM + Gemini embeddings.",
    )
    parser.add_argument(
        "--live-reranker",
        action="store_true",
        help="Use local ONNX cross-encoder reranker via fastembed.",
    )
    parser.add_argument(
        "--postgres",
        action="store_true",
        help="Use live PostgreSQL for both pgvector chunks & read-only SQL warehouse.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print every iteration's tool calls, arguments, and statuses.",
    )
    return parser


def agent_main(argv: Sequence[str] | None = None) -> int:
    """Run the Week 11 bounded tool-calling agent CLI (`rag-agent`)."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    audit_log.setLevel(logging.INFO)
    args = build_agent_parser().parse_args(argv)
    pdf_path, md_path = _ensure_corpus(args.raw_dir, regenerate=args.regenerate)

    settings = RagSettings()
    embedder = _resolve_embedder(live_gemini=args.live_gemini, settings=settings)
    llm = _resolve_llm(live_gemini=args.live_gemini, settings=settings)
    if embedder is None or llm is None:
        return 2
    reranker = _resolve_reranker(live_reranker=args.live_reranker, settings=settings)

    with (
        _open_store(use_pgvector=args.postgres, settings=settings) as store,
        _open_warehouse(
            use_postgres=args.postgres and settings.role == Role.ANALYST,
            settings=settings,
        ) as warehouse,
    ):
        if store is None or warehouse is None:
            return 2
        _index_visible_sources(pdf_path, md_path, store, embedder, settings.role)
        retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)
        agent = BoundedEnterpriseAgent(
            role=settings.role,
            llm=llm,
            account_retry_llm=llm.retry_client(settings.account_retry_model)
            if isinstance(llm, GeminiToolLLM)
            else None,
            retriever=retrievers[RetrievalMethod.HYBRID_RERANK],
            warehouse=warehouse,
            max_iterations=args.max_iterations,
            max_tool_calls=args.max_tool_calls,
        )
        response = agent.run(args.question)

    sys.stdout.write(
        f"\nModel: {response.model_name} | Stop: {response.stop_reason.value} | "
        f"Fallback: {response.fallback_used} | Iterations: {response.iterations} | "
        f"Tool Calls: {response.tool_calls_count} | "
        f"Latency: {response.total_latency_ms:.1f} ms\n\n"
    )
    if response.account_retry_used:
        sys.stdout.write("Account lookup required a model retry.\n")
    if response.usage is not None:
        sys.stdout.write(response.usage.describe() + "\n")
    sys.stdout.write(response.answer + "\n")

    if response.citations:
        sys.stdout.write("\nCitations:\n")
        for citation in response.citations:
            sys.stdout.write(f"  - {citation}\n")
    if response.sql_queries_executed:
        sys.stdout.write("\nRead-Only SQL Executed:\n")
        for sql in response.sql_queries_executed:
            sys.stdout.write(f"  - {sql}\n")
    if args.show_trace:
        sys.stdout.write("\nAgent Execution Trace:\n")
        for step in response.trace:
            calls_desc = ", ".join(
                f"{c.tool_name}({c.arguments})" for c in step.tool_calls
            )
            results_desc = ", ".join(
                f"{r.tool_name}:{'OK' if r.ok else 'ERR'}" for r in step.tool_results
            )
            sys.stdout.write(
                f"  [iter {step.iteration}] calls=[{calls_desc}] "
                f"results=[{results_desc}]\n"
            )
    return int(response.stop_reason == AgentStopReason.BLOCKED)


def build_mcp_parser() -> argparse.ArgumentParser:
    """Construct the Week 12 `rag-mcp` Model Context Protocol server CLI parser."""
    parser = argparse.ArgumentParser(
        prog="rag-mcp",
        description=(
            "Run the Enterprise RAG & Read-Only SQL Model Context Protocol (MCP) "
            "server over stdio or streamable-http."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio for desktop/IDE clients).",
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
        help="Use live Gemini embeddings + Gemini tool-calling LLM.",
    )
    parser.add_argument(
        "--live-reranker",
        action="store_true",
        help="Use local ONNX cross-encoder reranker via fastembed.",
    )
    parser.add_argument(
        "--postgres",
        action="store_true",
        help="Use live PostgreSQL for pgvector chunks & read-only SQL warehouse.",
    )
    parser.add_argument(
        "--print-client-config",
        action="store_true",
        help=(
            "Print a ready-to-paste `mcpServers` JSON snippet for Claude Desktop, "
            "Cursor, or other MCP hosts and exit."
        ),
    )
    return parser


def mcp_main(argv: Sequence[str] | None = None) -> int:
    """Run the Week 12 custom MCP server CLI (`rag-mcp`)."""
    # Keep MCP stdio framing clean: logs -> stderr, silence download progress bars.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )
    audit_log.setLevel(logging.INFO)
    args = build_mcp_parser().parse_args(argv)

    if args.print_client_config:
        config_snippet = build_mcp_client_config(
            project_dir=Path.cwd(),
            live_gemini=args.live_gemini,
            live_reranker=args.live_reranker,
            postgres=args.postgres,
        )
        sys.stdout.write(json.dumps(config_snippet, indent=2) + "\n")
        return 0

    pdf_path, md_path = _ensure_corpus(args.raw_dir, regenerate=args.regenerate)

    settings = RagSettings()
    embedder = _resolve_embedder(live_gemini=args.live_gemini, settings=settings)
    llm = _resolve_llm(live_gemini=args.live_gemini, settings=settings)
    if embedder is None or llm is None:
        return 2
    reranker = _resolve_reranker(live_reranker=args.live_reranker, settings=settings)

    with (
        _open_store(use_pgvector=args.postgres, settings=settings) as store,
        _open_warehouse(
            use_postgres=args.postgres and settings.role == Role.ANALYST,
            settings=settings,
        ) as warehouse,
    ):
        if store is None or warehouse is None:
            return 2
        _index_visible_sources(pdf_path, md_path, store, embedder, settings.role)
        scope = settings.role.scope(SearchFilters())
        chunks = [item.chunk for item in store.list_chunks(scope)]

        retrievers = build_retrieval_suite(store, embedder=embedder, reranker=reranker)
        retriever = retrievers[RetrievalMethod.HYBRID_RERANK]
        agent = BoundedEnterpriseAgent(
            role=settings.role,
            llm=llm,
            account_retry_llm=llm.retry_client(settings.account_retry_model)
            if isinstance(llm, GeminiToolLLM)
            else None,
            retriever=retriever,
            warehouse=warehouse,
            max_iterations=settings.agent_max_iterations,
            max_tool_calls=settings.agent_max_tool_calls,
        )
        server = build_mcp_server(
            role=settings.role,
            retriever=retriever,
            warehouse=warehouse,
            agent=agent,
            corpus_chunks=chunks,
            embedder_name=embedder.model_name,
            reranker_name=reranker.model_name,
            store_backend=type(store).__name__,
        )
        server.run(transport=args.transport)
    return 0


def build_golden_parser() -> argparse.ArgumentParser:
    """Construct the Week 13 `rag-golden` dataset validation & reporting CLI."""
    parser = argparse.ArgumentParser(
        prog="rag-golden",
        description=(
            "Validate Week 13 Golden Evaluation Dataset schema, stratified split "
            "balance, live corpus citation anchors, and live SQL ground truth."
        ),
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=DEFAULT_EVAL_DIR,
        help="Directory containing golden_dataset.jsonl and golden_dataset_meta.json.",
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
        help="Regenerate raw corpus files before validating citations.",
    )
    parser.add_argument(
        "--postgres",
        action="store_true",
        help="Validate SQL ground truth against live PostgreSQL instead of SQLite.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit the GoldenDatasetReport as machine-readable JSON.",
    )
    return parser


def golden_main(argv: Sequence[str] | None = None) -> int:
    """Run the Week 13 Golden Dataset validator & coverage report CLI (`rag-golden`)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_golden_parser().parse_args(argv)

    pdf_path, md_path = _ensure_corpus(args.raw_dir, regenerate=args.regenerate)
    dataset = load_golden_dataset(args.eval_dir)
    chunks = parse_corpus_chunks(pdf_path, md_path)

    settings = RagSettings()
    with _open_warehouse(use_postgres=args.postgres, settings=settings) as warehouse:
        if warehouse is None:
            return 2
        report = validate_golden_dataset(
            dataset,
            chunks=chunks,
            warehouse=warehouse,
        )

    if args.output_json:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(format_golden_report_markdown(dataset, report))

    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
