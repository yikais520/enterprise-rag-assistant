"""Unit and pipeline tests for Stage-2 cross-encoder rerankers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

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
    SearchQuery,
    StageScores,
    compute_content_hash,
    estimate_tokens,
    make_chunk_id,
)
from enterprise_rag_assistant.parsers import (
    LayoutAwarePdfParser,
    MarkdownStructureParser,
)
from enterprise_rag_assistant.rerankers import (
    HybridRerankRetriever,
    LexicalCrossEncoderReranker,
    LocalCrossEncoderReranker,
    rerank_candidates,
)
from enterprise_rag_assistant.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRRFRetriever,
)
from enterprise_rag_assistant.store import InMemoryChunkStore, index_chunks


class _FakeCrossEncoderBackend:
    """Deterministic test double for fastembed.TextCrossEncoder."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self,
        query: str,
        documents: Iterable[str],
        batch_size: int = 64,
        **kwargs: Any,
    ) -> Iterable[float]:
        docs_list = list(documents)
        self.calls.append((query, docs_list, batch_size))
        return list(self._scores)


def _make_chunk(idx: int, text: str) -> DocumentChunk:
    digest = compute_content_hash(text)
    return DocumentChunk(
        chunk_id=make_chunk_id("sop", ChunkingStrategy.LAYOUT_AWARE, idx, digest),
        text=text,
        metadata=ChunkMetadata(
            doc_id="sop",
            source_file="billing_escalation_sop.md",
            doc_title="SOP",
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=idx,
            page_start=1,
            page_end=1,
            section_path=("1. Escalation",),
            element_types=(ElementType.PARAGRAPH,),
            has_table=False,
            token_estimate=estimate_tokens(text),
            char_count=len(text),
            content_hash=digest,
        ),
    )


def test_local_cross_encoder_reranker_delegates_and_validates_scores() -> None:
    fake = _FakeCrossEncoderBackend(scores=[-1.2, 4.75])
    reranker = LocalCrossEncoderReranker(
        model_name="Xenova/ms-marco-MiniLM-L-6-v2",
        batch_size=16,
        backend=fake,
    )
    scores = reranker.score_pairs("SEV-1 SLA", ["doc a", "doc b"])
    assert scores == [-1.2, 4.75]
    assert fake.calls == [("SEV-1 SLA", ["doc a", "doc b"], 16)]
    assert reranker.score_pairs("SEV-1 SLA", []) == []

    bad_backend = _FakeCrossEncoderBackend(scores=[0.5])
    bad_reranker = LocalCrossEncoderReranker(backend=bad_backend)
    with pytest.raises(ValueError, match="returned 1 scores for 2 documents"):
        bad_reranker.score_pairs("q", ["doc a", "doc b"])


def test_rerank_candidates_promotes_winner_and_preserves_stage_scores() -> None:
    c1 = _make_chunk(0, "Generic billing overview without escalation rules.")
    c2 = _make_chunk(
        1, "SEV-1 FCC complaint routes to Regulatory Escalations in 2 hours."
    )

    stage1 = [
        RetrievedChunk.from_chunk(
            c1,
            rank=1,
            score=0.032,
            stage_scores=StageScores(bm25_rank=1, dense_rank=1, rrf_score=0.032),
        ),
        RetrievedChunk.from_chunk(
            c2,
            rank=2,
            score=0.025,
            stage_scores=StageScores(bm25_rank=3, dense_rank=2, rrf_score=0.025),
        ),
    ]

    fake = _FakeCrossEncoderBackend(scores=[-2.5, 6.125])
    reranker = LocalCrossEncoderReranker(backend=fake)
    reranked = rerank_candidates(
        "FCC complaint SLA", stage1, reranker=reranker, top_k=2
    )

    assert len(reranked) == 2
    # Stage-1 Rank #2 was promoted to Stage-2 Rank #1
    assert reranked[0].chunk.chunk_id == c2.chunk_id
    assert reranked[0].rank == 1
    assert reranked[0].score == 6.125
    # Upstream provenance from BM25, Dense, and RRF is preserved intact
    assert reranked[0].stage_scores.bm25_rank == 3
    assert reranked[0].stage_scores.dense_rank == 2
    assert reranked[0].stage_scores.rrf_score == 0.025
    assert reranked[0].stage_scores.rerank_score == 6.125


def test_lexical_reranker_and_full_hybrid_rerank_pipeline(tmp_path: Path) -> None:
    generate_all_corpus_files(tmp_path)
    pdf_doc = LayoutAwarePdfParser().parse(tmp_path / PDF_FILENAME)
    md_doc = MarkdownStructureParser().parse(tmp_path / MARKDOWN_FILENAME)
    chunks = [
        *LayoutAwareChunker().chunk(pdf_doc),
        *LayoutAwareChunker().chunk(md_doc),
    ]

    embedder = LocalLexicalEmbedder(dimensions=768)
    store = InMemoryChunkStore()
    index_chunks(chunks, embedder=embedder, store=store)

    hybrid = HybridRRFRetriever(BM25Retriever(store), DenseRetriever(store, embedder))
    pipeline = HybridRerankRetriever(hybrid, LexicalCrossEncoderReranker())

    resp = pipeline.retrieve(
        SearchQuery(
            text="What billing flags check PROMO_ENROLL_DT and SOC-5G-UNL?",
            top_k=3,
            candidate_k=12,
            method=RetrievalMethod.HYBRID_RERANK,
        )
    )
    assert resp.method == RetrievalMethod.HYBRID_RERANK
    assert len(resp.results) == 3
    top = resp.results[0]
    assert "PROMO_ENROLL_DT" in top.chunk.text
    assert "SOC-5G-UNL" in top.chunk.text
    assert top.stage_scores.rrf_score is not None
    assert top.stage_scores.rerank_score is not None
    assert top.citation.startswith("[billing_escalation_sop.md,")
