"""Week 10 retrieval evaluation harness: precision, recall, MRR, and NDCG@k.

Measures retrieval quality *before* touching any LLM generation prompts:
- Wires `parsers -> LayoutAwareChunker -> Embedder -> ChunkStore` end-to-end.
- Evaluates 4 retrieval methods side-by-side (`BM25`, `Dense`, `Hybrid RRF`,
  `Hybrid + Rerank`) across 16 grounded telecom queries sliced into 4 categories:
  `exact_code`, `semantic`, `table_lookup`, and `policy_exception`.
- Uses fact-anchored ground truth (`RetrievalEvalCase.matches_chunk`) so metrics
  remain stable across chunking budgets and storage backends (in-memory vs pgvector).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from enterprise_rag_assistant.chunkers import LayoutAwareChunker
from enterprise_rag_assistant.embeddings import Embedder
from enterprise_rag_assistant.models import (
    DocumentChunk,
    QueryCategory,
    QueryEvalResult,
    RetrievalBenchmarkSummary,
    RetrievalEvalCase,
    RetrievalMethod,
    SearchQuery,
)
from enterprise_rag_assistant.parsers import (
    LayoutAwarePdfParser,
    MarkdownStructureParser,
)
from enterprise_rag_assistant.rerankers import HybridRerankRetriever, Reranker
from enterprise_rag_assistant.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRRFRetriever,
    Retriever,
)
from enterprise_rag_assistant.store import ChunkStore, index_chunks

logger = logging.getLogger(__name__)

METHOD_ORDER: tuple[RetrievalMethod, ...] = (
    RetrievalMethod.BM25,
    RetrievalMethod.DENSE,
    RetrievalMethod.HYBRID_RRF,
    RetrievalMethod.HYBRID_RERANK,
)

CATEGORY_ORDER: tuple[QueryCategory, ...] = (
    QueryCategory.EXACT_CODE,
    QueryCategory.SEMANTIC,
    QueryCategory.TABLE_LOOKUP,
    QueryCategory.POLICY_EXCEPTION,
)


class RetrievalEvalReport(BaseModel):
    """Complete output of a Week 10 retrieval evaluation suite run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int = Field(..., ge=1)
    candidate_k: int = Field(..., ge=1)
    corpus_chunk_count: int = Field(..., ge=1)
    embedder_name: str = Field(..., min_length=1)
    reranker_name: str = Field(..., min_length=1)
    store_backend: str = Field(..., min_length=1)
    summaries: tuple[RetrievalBenchmarkSummary, ...]
    per_query_results: tuple[QueryEvalResult, ...]


def ingest_corpus(
    pdf_path: Path,
    markdown_path: Path,
    *,
    embedder: Embedder,
    store: ChunkStore,
    max_chars: int = 850,
    sources: tuple[str, ...] | None = None,
) -> list[DocumentChunk]:
    """Index only the requested source files. Benchmarks use the full fixture."""
    chunker = LayoutAwareChunker(max_chars=max_chars)
    chunks: list[DocumentChunk] = []
    if sources is None or pdf_path.name in sources:
        chunks.extend(chunker.chunk(LayoutAwarePdfParser().parse(pdf_path)))
    if sources is None or markdown_path.name in sources:
        chunks.extend(chunker.chunk(MarkdownStructureParser().parse(markdown_path)))

    written = index_chunks(chunks, embedder=embedder, store=store)
    logger.info(
        "Ingested %d layout-aware chunks into %s (%d rows upserted).",
        len(chunks),
        type(store).__name__,
        written,
    )
    return chunks


def build_retrieval_suite(
    store: ChunkStore,
    *,
    embedder: Embedder,
    reranker: Reranker,
) -> dict[RetrievalMethod, Retriever]:
    """Construct all 4 Week 10 retrieval pipelines sharing one ChunkStore."""
    bm25 = BM25Retriever(store)
    dense = DenseRetriever(store, embedder)
    hybrid_rrf = HybridRRFRetriever(bm25, dense)
    hybrid_rerank = HybridRerankRetriever(hybrid_rrf, reranker)
    return {
        RetrievalMethod.BM25: bm25,
        RetrievalMethod.DENSE: dense,
        RetrievalMethod.HYBRID_RRF: hybrid_rrf,
        RetrievalMethod.HYBRID_RERANK: hybrid_rerank,
    }


def build_default_eval_cases() -> list[RetrievalEvalCase]:
    """Return 16 curated retrieval evaluation cases across 4 diagnostic slices."""
    return [
        # --- EXACT_CODE: telecom SKUs, reason codes, billing flags, API headers ---
        RetrievalEvalCase(
            case_id="code-01",
            query=(
                "What retention action and manager audit rule applies to "
                "reason code RC-TRADE-VAL?"
            ),
            category=QueryCategory.EXACT_CODE,
            expected_source_file="billing_escalation_sop.md",
            required_text_snippets=("RC-TRADE-VAL", "REV-LOG-ADJ"),
            expected_section_keywords=("Reason Code",),
            notes="Exact hyphenated CRM reason code lookup.",
        ),
        RetrievalEvalCase(
            case_id="code-02",
            query=(
                "Why would a customer lose recurring trade-in credits if they "
                "downgrade below SOC-5G-UNL?"
            ),
            category=QueryCategory.EXACT_CODE,
            expected_source_file="billing_escalation_sop.md",
            required_text_snippets=("SOC-5G-UNL", "RATE_PLAN_ELIGIBLE"),
            expected_section_keywords=("Promo Drop",),
            notes="Exact SOC plan identifier and billing flag.",
        ),
        RetrievalEvalCase(
            case_id="code-03",
            query=(
                "What max credit and approval level correspond to promo code "
                "RET-GOLD-110?"
            ),
            category=QueryCategory.EXACT_CODE,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("RET-GOLD-110", "$110", "Manager"),
            expected_section_keywords=("Bill Credit Matrix",),
            notes="Exact promo code lookup inside PDF retention matrix.",
        ),
        RetrievalEvalCase(
            case_id="code-04",
            query=(
                "Which endpoint and header should analysts use to inspect "
                "missing accounts in dead_letter_records?"
            ),
            category=QueryCategory.EXACT_CODE,
            expected_source_file="billing_escalation_sop.md",
            required_text_snippets=("/v1/dead-letters", "X-Request-ID"),
            expected_section_keywords=("Quality Assurance",),
            notes="Exact table/endpoint/header technical identifiers.",
        ),
        # --- SEMANTIC: paraphrased user intent with low lexical overlap ---
        RetrievalEvalCase(
            case_id="sem-01",
            query=(
                "A customer got hit with surprise cruise ship phone charges after "
                "vacation — can we discount half the bill?"
            ),
            category=QueryCategory.SEMANTIC,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("maritime", "50 percent", "$250"),
            expected_section_keywords=("Operational Scenarios",),
            notes="Paraphrases international/maritime roaming bill shock.",
        ),
        RetrievalEvalCase(
            case_id="sem-02",
            query=(
                "Can a support rep refuse to give out a porting code while trying "
                "to convince a long-time subscriber to stay?"
            ),
            category=QueryCategory.SEMANTIC,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("Number Transfer PIN", "PORT-RELEASED"),
            expected_section_keywords=("Operational Scenarios",),
            notes="Paraphrases FCC number portability rules for Transfer PINs.",
        ),
        RetrievalEvalCase(
            case_id="sem-03",
            query=(
                "What happens if a mailed-in phone had an insurance replacement "
                "so its serial number doesn't match checkout?"
            ),
            category=QueryCategory.SEMANTIC,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("Assurant", "warranty swap IMEIs"),
            expected_section_keywords=("Operational Scenarios",),
            notes="Paraphrases Assurant warranty IMEI mismatch handling.",
        ),
        RetrievalEvalCase(
            case_id="sem-04",
            query=(
                "What triggers a two-week coaching program for support teams "
                "failing ticket review checks?"
            ),
            category=QueryCategory.SEMANTIC,
            expected_source_file="billing_escalation_sop.md",
            required_text_snippets=("90 percent", "14-day targeted coaching sprint"),
            expected_section_keywords=("Quality Assurance",),
            notes="Paraphrases QA calibration failure remediation.",
        ),
        # --- TABLE_LOOKUP: structured rows, cross-page tables, and footnotes ---
        RetrievalEvalCase(
            case_id="tbl-01",
            query=(
                "What is the maximum bill credit, approval level, and line "
                "commitment for an SMB-Flex critical churn account?"
            ),
            category=QueryCategory.TABLE_LOOKUP,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("SMB-Flex", "$200*", "RET-SMB-200"),
            expected_section_keywords=("Bill Credit Matrix",),
            notes="Bottom row of cross-page PDF table + attached footnote.",
        ),
        RetrievalEvalCase(
            case_id="tbl-02",
            query=(
                "What is the first response SLA and escalation queue for a SEV-2 "
                "high-ARPU churn alert?"
            ),
            category=QueryCategory.TABLE_LOOKUP,
            expected_source_file="billing_escalation_sop.md",
            required_text_snippets=("SEV-2", "4 hours", "Executive Retention Desk"),
            expected_section_keywords=("Escalation SLA Matrix",),
            notes="Markdown SLA matrix row lookup.",
        ),
        RetrievalEvalCase(
            case_id="tbl-03",
            query=(
                "What credit cap, promo code, and tenure floor applies to a "
                "Silver customer in the High churn band?"
            ),
            category=QueryCategory.TABLE_LOOKUP,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("Silver", "RET-SILV-050", "$50"),
            expected_section_keywords=("Bill Credit Matrix",),
            notes="Page 2 continuation row of the split retention matrix.",
        ),
        RetrievalEvalCase(
            case_id="tbl-04",
            query=(
                "For a duplicate charge or autopay misfire, what CRM reason code "
                "and inconvenience credit should be applied?"
            ),
            category=QueryCategory.TABLE_LOOKUP,
            expected_source_file="billing_escalation_sop.md",
            required_text_snippets=("RC-BILL-ERR", "$15 inconvenience credit"),
            expected_section_keywords=("Reason Code",),
            notes="Markdown reason-code table lookup by symptom description.",
        ),
        # --- POLICY_EXCEPTION: nuanced guardrails, overrides, compliance traps ---
        RetrievalEvalCase(
            case_id="exc-01",
            query=(
                "Can a subscriber who already received a retention credit two "
                "months ago get another bill credit if their churn score is critical?"
            ),
            category=QueryCategory.POLICY_EXCEPTION,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("90 calendar days", "strictly ineligible"),
            expected_section_keywords=("Disqualifying Policy Exceptions",),
            notes="Tests 90-day lookback disqualification rule.",
        ),
        RetrievalEvalCase(
            case_id="exc-02",
            query=(
                "During December in the West region, can a Manager approve a $110 "
                "retention credit without Director sign-off?"
            ),
            category=QueryCategory.POLICY_EXCEPTION,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("West and South regions", "Director"),
            expected_section_keywords=("Regional Promo Freeze",),
            notes="Tests holiday promo freeze override over standard matrix.",
        ),
        RetrievalEvalCase(
            case_id="exc-03",
            query=(
                "Does a localized indoor weak signal complaint qualify for a "
                "2-day macro-tower outage credit?"
            ),
            category=QueryCategory.POLICY_EXCEPTION,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("Localized indoor signal", "do not qualify"),
            expected_section_keywords=("Operational Scenarios",),
            notes="Tests negative eligibility boundary for outage credits.",
        ),
        RetrievalEvalCase(
            case_id="exc-04",
            query=(
                "What happens if an agent enrolls a subscriber in a recurring "
                "add-on without recorded verbal consent?"
            ),
            category=QueryCategory.POLICY_EXCEPTION,
            expected_source_file="q4_retention_policy_playbook.pdf",
            required_text_snippets=("billing cramming", "Regulatory Compliance"),
            expected_section_keywords=("Governance",),
            notes="Tests FCC/TCPA compliance callout retrieval.",
        ),
    ]


def compute_ndcg_at_k(
    relevance_flags: Sequence[int],
    *,
    total_relevant: int,
    k: int,
) -> float:
    """Compute binary NDCG@k given retrieved relevance flags (0 or 1)."""
    if total_relevant <= 0 or k <= 0:
        return 0.0

    dcg = 0.0
    for rank, rel in enumerate(relevance_flags[:k], start=1):
        if rel:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_query(
    case: RetrievalEvalCase,
    retriever: Retriever,
    *,
    relevant_chunk_ids: frozenset[str],
    top_k: int = 3,
    candidate_k: int = 15,
    rrf_k: int = 60,
) -> QueryEvalResult:
    """Run one RetrievalEvalCase against one Retriever and compute IR metrics."""
    effective_candidate_k = max(candidate_k, top_k)
    query = SearchQuery(
        text=case.query,
        top_k=top_k,
        candidate_k=effective_candidate_k,
        method=retriever.method,
        rrf_k=rrf_k,
    )
    response = retriever.retrieve(query)
    hits = response.results[:top_k]

    rel_flags = [1 if hit.chunk.chunk_id in relevant_chunk_ids else 0 for hit in hits]
    num_relevant_retrieved = sum(rel_flags)
    hit_at_k = num_relevant_retrieved > 0

    recall_at_k = (
        num_relevant_retrieved / len(relevant_chunk_ids) if relevant_chunk_ids else 0.0
    )
    precision_at_k = num_relevant_retrieved / top_k

    first_relevant_rank: int | None = None
    for rank, flag in enumerate(rel_flags, start=1):
        if flag == 1:
            first_relevant_rank = rank
            break

    reciprocal_rank = (
        1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0
    )
    ndcg_at_k = compute_ndcg_at_k(
        rel_flags,
        total_relevant=len(relevant_chunk_ids),
        k=top_k,
    )

    return QueryEvalResult(
        case_id=case.case_id,
        category=case.category,
        method=retriever.method,
        k=top_k,
        hit_at_k=hit_at_k,
        recall_at_k=round(recall_at_k, 4),
        precision_at_k=round(precision_at_k, 4),
        reciprocal_rank=round(reciprocal_rank, 4),
        ndcg_at_k=round(ndcg_at_k, 4),
        first_relevant_rank=first_relevant_rank,
        latency_ms=response.latency_ms,
        top_citations=tuple(hit.citation for hit in hits),
    )


def summarize_eval_results(
    results: Sequence[QueryEvalResult],
    *,
    method: RetrievalMethod,
    k: int,
) -> RetrievalBenchmarkSummary:
    """Aggregate per-query metrics into one RetrievalBenchmarkSummary."""
    filtered = [r for r in results if r.method == method]
    if not filtered:
        raise ValueError(f"No evaluation results found for method {method.value}.")

    n = len(filtered)
    return RetrievalBenchmarkSummary(
        method=method,
        k=k,
        total_queries=n,
        hit_rate_at_k=round(sum(1 for r in filtered if r.hit_at_k) / n, 4),
        mean_recall_at_k=round(sum(r.recall_at_k for r in filtered) / n, 4),
        mean_precision_at_k=round(sum(r.precision_at_k for r in filtered) / n, 4),
        mrr=round(sum(r.reciprocal_rank for r in filtered) / n, 4),
        mean_ndcg_at_k=round(sum(r.ndcg_at_k for r in filtered) / n, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in filtered) / n, 2),
    )


def run_retrieval_eval(
    retrievers: Mapping[RetrievalMethod, Retriever],
    cases: Sequence[RetrievalEvalCase],
    corpus_chunks: Sequence[DocumentChunk],
    *,
    top_k: int = 3,
    candidate_k: int = 15,
    rrf_k: int = 60,
    embedder_name: str = "unknown",
    reranker_name: str = "unknown",
    store_backend: str = "InMemoryChunkStore",
) -> RetrievalEvalReport:
    """Evaluate every retriever over every case and return a full report."""
    if not cases:
        raise ValueError("At least one RetrievalEvalCase is required.")
    if not corpus_chunks:
        raise ValueError("corpus_chunks cannot be empty.")

    # Precompute ground-truth relevant chunk IDs per eval case
    relevant_map: dict[str, frozenset[str]] = {}
    for case in cases:
        matched_ids = frozenset(
            c.chunk_id for c in corpus_chunks if case.matches_chunk(c)
        )
        if not matched_ids:
            raise ValueError(
                f"Eval case '{case.case_id}' matched 0 chunks in corpus — "
                "check expected_source_file and required_text_snippets."
            )
        relevant_map[case.case_id] = matched_ids

    ordered_methods = [m for m in METHOD_ORDER if m in retrievers]
    all_results: list[QueryEvalResult] = []
    summaries: list[RetrievalBenchmarkSummary] = []

    for method in ordered_methods:
        retriever = retrievers[method]
        method_results = [
            evaluate_query(
                case,
                retriever,
                relevant_chunk_ids=relevant_map[case.case_id],
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
            )
            for case in cases
        ]
        all_results.extend(method_results)
        summaries.append(summarize_eval_results(method_results, method=method, k=top_k))

    return RetrievalEvalReport(
        k=top_k,
        candidate_k=max(candidate_k, top_k),
        corpus_chunk_count=len(corpus_chunks),
        embedder_name=embedder_name,
        reranker_name=reranker_name,
        store_backend=store_backend,
        summaries=tuple(summaries),
        per_query_results=tuple(all_results),
    )


def format_eval_summary_markdown(
    summaries: Sequence[RetrievalBenchmarkSummary],
) -> str:
    """Render overall retrieval metrics as a GitHub-Flavored Markdown table."""
    if not summaries:
        return ""
    k = summaries[0].k
    lines = [
        f"| Retrieval Method | Hit@{k} | Recall@{k} | Precision@{k} | "
        f"MRR | NDCG@{k} | Avg Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.method.value}` | {s.hit_rate_at_k * 100:.1f}% | "
            f"{s.mean_recall_at_k * 100:.1f}% | {s.mean_precision_at_k * 100:.1f}% | "
            f"{s.mrr:.3f} | {s.mean_ndcg_at_k:.3f} | {s.avg_latency_ms:.2f} |"
        )
    return "\n".join(lines)


def format_category_breakdown_markdown(
    results: Sequence[QueryEvalResult],
    *,
    k: int,
) -> str:
    """Render per-QueryCategory MRR (and Hit@k) across all evaluated methods."""
    present_methods = [m for m in METHOD_ORDER if any(r.method == m for r in results)]
    if not present_methods:
        return ""

    header = (
        "| Query Category | Queries | "
        + " | ".join(f"`{m.value}` MRR (Hit@{k})" for m in present_methods)
        + " |"
    )
    sep = "| :--- | ---: | " + " | ".join("---:" for _ in present_methods) + " |"
    lines = [header, sep]

    for category in CATEGORY_ORDER:
        cat_rows = [r for r in results if r.category == category]
        if not cat_rows:
            continue
        query_count = len({r.case_id for r in cat_rows})
        cells: list[str] = []
        for method in present_methods:
            m_rows = [r for r in cat_rows if r.method == method]
            if not m_rows:
                cells.append("n/a")
                continue
            mrr = sum(r.reciprocal_rank for r in m_rows) / len(m_rows)
            hit_pct = 100.0 * sum(1 for r in m_rows if r.hit_at_k) / len(m_rows)
            cells.append(f"{mrr:.3f} ({hit_pct:.0f}%)")
        lines.append(
            f"| `{category.value}` | {query_count} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def format_rank_diagnostics(results: Sequence[QueryEvalResult]) -> str:
    """Render per-query rank table (`BM25 -> Dense -> RRF -> Rerank`) for debugging."""
    present_methods = [m for m in METHOD_ORDER if any(r.method == m for r in results)]
    if not present_methods:
        return ""

    by_case: dict[str, dict[RetrievalMethod, QueryEvalResult]] = {}
    case_order: list[str] = []
    for r in results:
        if r.case_id not in by_case:
            by_case[r.case_id] = {}
            case_order.append(r.case_id)
        by_case[r.case_id][r.method] = r

    header = (
        "| Case ID | Category | "
        + " | ".join(f"`{m.value}`" for m in present_methods)
        + " |"
    )
    sep = "| :--- | :--- | " + " | ".join(":---:" for _ in present_methods) + " |"
    lines = [header, sep]

    for case_id in case_order:
        row_map = by_case[case_id]
        category = next(iter(row_map.values())).category.value
        ranks = [
            f"#{row_map[m].first_relevant_rank}"
            if m in row_map and row_map[m].first_relevant_rank is not None
            else "miss"
            for m in present_methods
        ]
        lines.append(f"| `{case_id}` | `{category}` | " + " | ".join(ranks) + " |")
    return "\n".join(lines)
