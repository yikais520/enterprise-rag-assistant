"""Stage-2 cross-encoder reranking & full Hybrid -> Rerank retrieval pipeline.

Why add a cross-encoder after Hybrid RRF?
- Stage 1 (BM25 + Dense Embeddings) encodes queries and chunks *independently*,
  making it fast over large corpora (high recall), but blind to fine-grained
  token-to-token interactions (e.g., "SEV-2 vs. SEV-3 churn score thresholds" or
  "requires Manager Audit if >$200").
- Stage 2 (Cross-Encoder Reranker) reads `(query, chunk_text)` *jointly* with full
  cross-attention over only the top `candidate_k` (~15) Stage-1 hits, promoting
  the exact policy clause or table row to Rank #1-#3.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from enterprise_rag_assistant.models import (
    RetrievalMethod,
    RetrievalResponse,
    RetrievedChunk,
    SearchQuery,
)
from enterprise_rag_assistant.retrievers import HybridRRFRetriever, tokenize_for_bm25

logger = logging.getLogger(__name__)


class _CrossEncoderBackend(Protocol):
    """Minimal duck-typed protocol matching fastembed's TextCrossEncoder."""

    def rerank(
        self,
        query: str,
        documents: Iterable[str],
        batch_size: int = 64,
        **kwargs: Any,
    ) -> Iterable[float]: ...


class Reranker(Protocol):
    """Common interface for Stage-2 reranking models."""

    model_name: str

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score each `(query, document)` pair jointly; higher means more relevant."""
        ...


class LocalCrossEncoderReranker:
    """Local CPU ONNX cross-encoder powered by `fastembed` (zero PyTorch, $0 API cost).

    Default model: `Xenova/ms-marco-MiniLM-L-6-v2` (~23 MB ONNX).
    Alternative supported models include `BAAI/bge-reranker-base` and
    `Xenova/ms-marco-MiniLM-L-12-v2`.

    Model weights are loaded lazily on first `score_pairs()` call so importing or
    constructing the class never triggers network downloads during offline unit tests.
    """

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 32,
        cache_dir: str | None = None,
        backend: _CrossEncoderBackend | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        self.model_name = model_name
        self._batch_size = batch_size
        self._cache_dir = cache_dir
        self._backend: _CrossEncoderBackend | None = backend

    def _get_backend(self) -> _CrossEncoderBackend:
        if self._backend is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            logger.info("Loading local ONNX cross-encoder model: %s", self.model_name)
            self._backend = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=self._cache_dir,
            )
        return self._backend

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        backend = self._get_backend()
        raw_scores = backend.rerank(
            query=query,
            documents=list(documents),
            batch_size=self._batch_size,
        )
        scores = [float(score) for score in raw_scores]
        if len(scores) != len(documents):
            raise ValueError(
                f"Reranker returned {len(scores)} scores "
                f"for {len(documents)} documents."
            )
        return scores


class LexicalCrossEncoderReranker:
    """Deterministic zero-download reranker fallback for offline tests & GitHub CI.

    Approximates joint `(query, document)` interaction by combining:
    1. Query term coverage ratio (fraction of unique query terms present in doc),
    2. Adjacent bigram phrase overlap (rewards phrases appearing together),
    3. Exact compound identifier match bonus (e.g., `RC-TRADE-VAL`, `SEV-1`).
    """

    def __init__(self, model_name: str = "local-lexical-reranker-v1") -> None:
        self.model_name = model_name

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []

        q_tokens = tokenize_for_bm25(query)
        q_unique = set(q_tokens)
        if not q_unique:
            return [0.0 for _ in documents]

        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        q_codes = {tok for tok in q_unique if "-" in tok or "_" in tok}

        scores: list[float] = []
        for doc in documents:
            d_tokens = tokenize_for_bm25(doc)
            d_unique = set(d_tokens)
            if not d_unique:
                scores.append(0.0)
                continue

            coverage = len(q_unique & d_unique) / len(q_unique)

            bigram_score = 0.0
            if q_bigrams:
                d_bigrams = set(zip(d_tokens, d_tokens[1:], strict=False))
                bigram_score = len(q_bigrams & d_bigrams) / len(q_bigrams)

            code_bonus = 0.0
            if q_codes:
                code_bonus = len(q_codes & d_unique) / len(q_codes)

            joint_score = 0.50 * coverage + 0.30 * bigram_score + 0.20 * code_bonus
            scores.append(round(joint_score, 6))
        return scores


def rerank_candidates(
    query: str,
    candidates: Sequence[RetrievedChunk],
    *,
    reranker: Reranker,
    top_k: int,
) -> list[RetrievedChunk]:
    """Rerank Stage-1 candidates while preserving all upstream StageScores."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not candidates:
        return []

    documents = [hit.chunk.text for hit in candidates]
    scores = reranker.score_pairs(query, documents)

    rescored: list[tuple[RetrievedChunk, float]] = [
        (hit, round(score, 6))
        for hit, score in zip(candidates, scores, strict=True)
    ]
    # Primary: cross-encoder score DESC; tie-break: Stage-1 score DESC, then chunk_id
    rescored.sort(key=lambda item: (-item[1], -item[0].score, item[0].chunk.chunk_id))

    return [
        RetrievedChunk.from_chunk(
            hit.chunk,
            rank=idx,
            score=rerank_score,
            stage_scores=hit.stage_scores.model_copy(
                update={"rerank_score": rerank_score}
            ),
        )
        for idx, (hit, rerank_score) in enumerate(rescored[:top_k], start=1)
    ]


class HybridRerankRetriever:
    """Two-stage production retriever: Stage-1 Hybrid RRF -> Stage-2 Cross-Encoder."""

    method: RetrievalMethod = RetrievalMethod.HYBRID_RERANK

    def __init__(
        self,
        hybrid_retriever: HybridRRFRetriever,
        reranker: Reranker,
    ) -> None:
        self._hybrid = hybrid_retriever
        self._reranker = reranker

    def retrieve(self, query: SearchQuery) -> RetrievalResponse:
        started = time.perf_counter()

        # Stage 1: pull high-recall candidate pool (`candidate_k`) from Hybrid RRF
        stage1_query = query.model_copy(
            update={"top_k": query.candidate_k, "method": RetrievalMethod.HYBRID_RRF}
        )
        stage1_resp = self._hybrid.retrieve(stage1_query)

        # Stage 2: jointly score `(query, chunk)` pairs and promote top_k winners
        reranked_hits = rerank_candidates(
            query.text,
            stage1_resp.results,
            reranker=self._reranker,
            top_k=query.top_k,
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.debug(
            "HybridRerank (%s): %d Stage-1 candidates -> top %d in %.2f ms",
            self._reranker.model_name,
            len(stage1_resp.results),
            len(reranked_hits),
            elapsed_ms,
        )
        return RetrievalResponse(
            query=query.text,
            method=self.method,
            results=tuple(reranked_hits),
            total_candidates_considered=stage1_resp.total_candidates_considered,
            latency_ms=round(elapsed_ms, 3),
        )
