"""Unit and corpus tests for BM25, Dense, and Hybrid RRF retrievers."""

from __future__ import annotations

from pathlib import Path

import pytest

from enterprise_rag_assistant.chunkers import LayoutAwareChunker
from enterprise_rag_assistant.corpus_generator import (
    MARKDOWN_FILENAME,
    PDF_FILENAME,
    generate_all_corpus_files,
)
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.models import (
    ChunkingStrategy,
    ChunkMetadata,
    DocumentChunk,
    ElementType,
    RetrievalMethod,
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
    compute_content_hash,
    estimate_tokens,
    make_chunk_id,
)
from enterprise_rag_assistant.parsers import (
    LayoutAwarePdfParser,
    MarkdownStructureParser,
)
from enterprise_rag_assistant.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRRFRetriever,
    fuse_rrf,
    tokenize_for_bm25,
)
from enterprise_rag_assistant.store import InMemoryChunkStore, index_chunks


def _make_chunk(
    chunk_index: int, text: str, source_file: str = "sop.md"
) -> DocumentChunk:
    digest = compute_content_hash(text)
    return DocumentChunk(
        chunk_id=make_chunk_id(
            "doc", ChunkingStrategy.LAYOUT_AWARE, chunk_index, digest
        ),
        text=text,
        metadata=ChunkMetadata(
            doc_id="doc",
            source_file=source_file,
            doc_title="SOP",
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=chunk_index,
            page_start=1,
            page_end=1,
            section_path=("2. CRM Reason Code Mapping",),
            element_types=(ElementType.PARAGRAPH,),
            has_table=False,
            token_estimate=estimate_tokens(text),
            char_count=len(text),
            content_hash=digest,
        ),
    )


def test_tokenize_for_bm25_preserves_telecom_codes_and_subtokens() -> None:
    tokens = tokenize_for_bm25(
        "Check RC-TRADE-VAL, PROMO_ENROLL_DT, and SOC-5G-UNL for SEV-1!"
    )
    assert "rc-trade-val" in tokens
    assert "trade" in tokens
    assert "promo_enroll_dt" in tokens
    assert "enroll" in tokens
    assert "soc-5g-unl" in tokens
    assert "5g" in tokens
    assert "sev-1" in tokens
    # Common stopwords removed
    assert "and" not in tokens
    assert "for" not in tokens


def test_fuse_rrf_boosts_consensus_hits_over_single_engine_rank1() -> None:
    c_bm25_only = _make_chunk(0, "Only BM25 ranked this first.")
    c_dense_only = _make_chunk(1, "Only Dense ranked this first.")
    c_consensus = _make_chunk(2, "Both BM25 and Dense agreed on this chunk.")

    bm25_hits = [
        RetrievedChunk.from_chunk(c_bm25_only, rank=1, score=12.0),
        RetrievedChunk.from_chunk(c_consensus, rank=2, score=10.5),
    ]
    dense_hits = [
        RetrievedChunk.from_chunk(c_dense_only, rank=1, score=0.91),
        RetrievedChunk.from_chunk(c_consensus, rank=2, score=0.88),
    ]

    fused = fuse_rrf(bm25_hits, dense_hits, rrf_k=60, top_k=3)
    assert [hit.chunk.chunk_id for hit in fused] == [
        c_consensus.chunk_id,
        c_bm25_only.chunk_id,
        c_dense_only.chunk_id,
    ]
    # Consensus chunk gets 1/62 + 1/62 = 2/62 ~= 0.032258
    assert fused[0].score == pytest.approx(2.0 / 62.0, abs=1e-6)
    assert fused[0].stage_scores.bm25_rank == 2
    assert fused[0].stage_scores.dense_rank == 2
    assert fused[0].stage_scores.rrf_score == fused[0].score


def test_bm25_dense_and_hybrid_retrievers_on_real_telecom_corpus(
    tmp_path: Path,
) -> None:
    generate_all_corpus_files(tmp_path)
    pdf_doc = LayoutAwarePdfParser().parse(tmp_path / PDF_FILENAME)
    md_doc = MarkdownStructureParser().parse(tmp_path / MARKDOWN_FILENAME)

    chunker = LayoutAwareChunker()
    chunks = [*chunker.chunk(pdf_doc), *chunker.chunk(md_doc)]

    embedder = LocalLexicalEmbedder(dimensions=768)
    store = InMemoryChunkStore()
    index_chunks(chunks, embedder=embedder, store=store)

    bm25 = BM25Retriever(store)
    dense = DenseRetriever(store, embedder)
    hybrid = HybridRRFRetriever(bm25, dense)

    # Exact telecom SKU query: BM25 & Hybrid must retrieve the exact code chunk #1
    code_query = SearchQuery(
        text="What adjustment code and cap apply to RC-TRADE-VAL?",
        top_k=3,
        candidate_k=10,
        method=RetrievalMethod.HYBRID_RRF,
    )
    bm25_resp = bm25.retrieve(code_query)
    dense_resp = dense.retrieve(code_query)
    hybrid_resp = hybrid.retrieve(code_query)

    assert bm25_resp.results
    assert "RC-TRADE-VAL" in bm25_resp.results[0].chunk.text
    assert "REV-LOG-ADJ" in bm25_resp.results[0].chunk.text

    assert dense_resp.results
    assert dense_resp.results[0].stage_scores.dense_rank == 1

    assert hybrid_resp.results
    top_hit = hybrid_resp.results[0]
    assert "RC-TRADE-VAL" in top_hit.chunk.text
    assert top_hit.stage_scores.rrf_score is not None
    assert top_hit.stage_scores.bm25_rank is not None
    assert top_hit.citation.startswith("[billing_escalation_sop.md,")

    # Verify pre-filtering restricts results cleanly to the PDF playbook
    filtered_query = SearchQuery(
        text="bill credit cap platinum tier",
        top_k=3,
        candidate_k=10,
        filters=SearchFilters(source_files=(PDF_FILENAME,), has_table=True),
    )
    filtered_resp = hybrid.retrieve(filtered_query)
    assert filtered_resp.results
    assert all(
        hit.chunk.metadata.source_file == PDF_FILENAME and hit.chunk.metadata.has_table
        for hit in filtered_resp.results
    )
