"""Stage-1 retrieval engines: Okapi BM25, Dense Vector, and Hybrid RRF fusion.

System design rationale:
- Sparse BM25 excels on exact telecom codes, promo SKUs, and field names
  (e.g., `RC-TRADE-VAL`, `SOC-5G-UNL`, `PROMO_ENROLL_DT`, `SEV-1`).
- Dense embeddings (`gemini-embedding-001`) excel on paraphrased intent and
  conceptual policy questions where exact keywords don't appear.
- Reciprocal Rank Fusion (RRF) merges both ranked lists using rank positions
  rather than raw scores—avoiding scale mismatch between unbounded BM25 scores
  and tightly clustered cosine similarities.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from enterprise_rag_assistant.embeddings import Embedder
from enterprise_rag_assistant.models import (
    DocumentChunk,
    RetrievalMethod,
    RetrievalResponse,
    RetrievedChunk,
    SearchQuery,
    StageScores,
)
from enterprise_rag_assistant.store import ChunkStore

logger = logging.getLogger(__name__)

# Matches alphanumeric words AND compound telecom/SKU identifiers with '-' or '_'
# (e.g., RC-TRADE-VAL, SOC-5G-UNL, PROMO_ENROLL_DT, SEV-1, $250 -> 250).
_COMPOUND_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")

_BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


class Retriever(Protocol):
    """Common interface for single-stage and multi-stage retrievers."""

    method: RetrievalMethod

    def retrieve(self, query: SearchQuery) -> RetrievalResponse:
        """Execute a SearchQuery and return ranked RetrievedChunks with provenance."""
        ...


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving compound enterprise codes AND their sub-parts.

    Example:
        "Check RC-TRADE-VAL and SOC-5G-UNL"
        -> ["check", "rc-trade-val", "rc", "trade", "val",
            "soc-5g-unl", "soc", "5g", "unl"]

    Keeping the full compound code yields high IDF on exact SKU/reason-code queries,
    while emitting sub-parts allows partial natural-language queries ("trade", "5g")
    to match too.
    """
    tokens: list[str] = []
    for raw in _COMPOUND_TOKEN_RE.findall(text.lower()):
        if "-" in raw or "_" in raw:
            # Always preserve the exact compound identifier verbatim.
            tokens.append(raw)
            for part in re.split(r"[-_]+", raw):
                if len(part) >= 2 and part not in _BM25_STOPWORDS:
                    tokens.append(part)
        elif len(raw) >= 2 and raw not in _BM25_STOPWORDS:
            tokens.append(raw)
    return tokens


def _chunk_bm25_document_tokens(chunk: DocumentChunk) -> list[str]:
    """Build indexable BM25 tokens from a chunk's text and section hierarchy."""
    section_text = " ".join(chunk.metadata.section_path)
    combined = f"{section_text} {chunk.text}" if section_text else chunk.text
    return tokenize_for_bm25(combined)


class BM25Retriever:
    """Exact Okapi BM25 retriever over any ChunkStore's pre-filtered chunks.

    Parameters:
        k1: Term-frequency saturation factor (standard default 1.5).
        b: Document length normalization factor (standard default 0.75).
    """

    method: RetrievalMethod = RetrievalMethod.BM25

    def __init__(
        self,
        store: ChunkStore,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("BM25 k1 must be > 0.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("BM25 b must be within [0.0, 1.0].")
        self._store = store
        self._k1 = k1
        self._b = b

    def retrieve(self, query: SearchQuery) -> RetrievalResponse:
        started = time.perf_counter()
        query_tokens = tokenize_for_bm25(query.text)
        indexed_chunks = self._store.list_chunks(query.filters)

        if not query_tokens or not indexed_chunks:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return RetrievalResponse(
                query=query.text,
                method=self.method,
                results=(),
                total_candidates_considered=len(indexed_chunks),
                latency_ms=round(elapsed_ms, 3),
            )

        doc_tokens_list = [
            _chunk_bm25_document_tokens(item.chunk) for item in indexed_chunks
        ]
        num_docs = len(doc_tokens_list)
        avg_dl = sum(len(toks) for toks in doc_tokens_list) / max(1, num_docs)

        # Document frequency per term across the filtered candidate corpus
        df: Counter[str] = Counter()
        term_freqs: list[Counter[str]] = []
        for toks in doc_tokens_list:
            tf = Counter(toks)
            term_freqs.append(tf)
            for term in tf:
                df[term] += 1

        # Unique query terms (preserve order for deterministic summation)
        unique_query_terms = list(dict.fromkeys(query_tokens))

        scored: list[tuple[DocumentChunk, float]] = []
        for item, toks, tf in zip(
            indexed_chunks, doc_tokens_list, term_freqs, strict=True
        ):
            doc_len = len(toks)
            score = 0.0
            for term in unique_query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                doc_freq = df.get(term, 0)
                # Standard Robertson-Sparck Jones smoothed IDF (always >= 0)
                idf = math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = freq + self._k1 * (
                    1.0 - self._b + self._b * (doc_len / max(1e-9, avg_dl))
                )
                score += idf * (freq * (self._k1 + 1.0) / denom)

            if score > 0.0:
                scored.append((item.chunk, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        top_hits = tuple(
            RetrievedChunk.from_chunk(
                chunk,
                rank=idx,
                score=round(score, 6),
                stage_scores=StageScores(bm25_score=round(score, 6), bm25_rank=idx),
            )
            for idx, (chunk, score) in enumerate(scored[: query.top_k], start=1)
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return RetrievalResponse(
            query=query.text,
            method=self.method,
            results=top_hits,
            total_candidates_considered=len(indexed_chunks),
            latency_ms=round(elapsed_ms, 3),
        )


class DenseRetriever:
    """Semantic dense vector retriever delegating cosine search to ChunkStore.

    When backed by `PostgresChunkStore`, similarity search executes inside PostgreSQL
    via the `pgvector` HNSW index (`embedding <=> query_vec`).
    """

    method: RetrievalMethod = RetrievalMethod.DENSE

    def __init__(self, store: ChunkStore, embedder: Embedder) -> None:
        self._store = store
        self._embedder = embedder

    def retrieve(self, query: SearchQuery) -> RetrievalResponse:
        started = time.perf_counter()
        query_vec = self._embedder.embed_texts([query.text])[0]
        raw_hits = self._store.dense_search(
            query_vec,
            top_k=query.top_k,
            filters=query.filters,
        )
        total_considered = self._store.count(query.filters)

        top_hits = tuple(
            RetrievedChunk.from_chunk(
                chunk,
                rank=idx,
                score=round(score, 6),
                stage_scores=StageScores(dense_score=round(score, 6), dense_rank=idx),
            )
            for idx, (chunk, score) in enumerate(raw_hits, start=1)
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return RetrievalResponse(
            query=query.text,
            method=self.method,
            results=top_hits,
            total_candidates_considered=total_considered,
            latency_ms=round(elapsed_ms, 3),
        )


def fuse_rrf(
    bm25_hits: Sequence[RetrievedChunk],
    dense_hits: Sequence[RetrievedChunk],
    *,
    rrf_k: int = 60,
    top_k: int = 5,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """Fuse sparse (BM25) and dense ranked lists via Reciprocal Rank Fusion (RRF).

    Score formula:
        RRF(d) = bm25_weight / (rrf_k + rank_bm25(d))
               + dense_weight / (rrf_k + rank_dense(d))

    Chunks retrieved by BOTH lexical and semantic engines naturally receive a
    consensus boost, while high-ranking single-engine hits (e.g., exact SKU codes)
    remain strongly represented.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    chunks_by_id: dict[str, DocumentChunk] = {}
    bm25_map: dict[str, tuple[int, float]] = {}
    dense_map: dict[str, tuple[int, float]] = {}

    for hit in bm25_hits:
        cid = hit.chunk.chunk_id
        chunks_by_id[cid] = hit.chunk
        bm25_map[cid] = (hit.rank, hit.score)

    for hit in dense_hits:
        cid = hit.chunk.chunk_id
        chunks_by_id[cid] = hit.chunk
        dense_map[cid] = (hit.rank, hit.score)

    fused: list[tuple[DocumentChunk, float, StageScores]] = []
    for cid, chunk in chunks_by_id.items():
        rrf_score = 0.0
        bm25_rank: int | None = None
        bm25_score: float | None = None
        dense_rank: int | None = None
        dense_score: float | None = None

        if cid in bm25_map:
            bm25_rank, bm25_score = bm25_map[cid]
            rrf_score += bm25_weight / (rrf_k + bm25_rank)
        if cid in dense_map:
            dense_rank, dense_score = dense_map[cid]
            rrf_score += dense_weight / (rrf_k + dense_rank)

        rounded_rrf = round(rrf_score, 6)
        fused.append(
            (
                chunk,
                rounded_rrf,
                StageScores(
                    bm25_score=bm25_score,
                    bm25_rank=bm25_rank,
                    dense_score=dense_score,
                    dense_rank=dense_rank,
                    rrf_score=rounded_rrf,
                ),
            )
        )

    fused.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return [
        RetrievedChunk.from_chunk(
            chunk,
            rank=idx,
            score=score,
            stage_scores=stage_scores,
        )
        for idx, (chunk, score, stage_scores) in enumerate(fused[:top_k], start=1)
    ]


class HybridRRFRetriever:
    """Hybrid Stage-1 retriever combining BM25 + Dense search via RRF."""

    method: RetrievalMethod = RetrievalMethod.HYBRID_RRF

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        *,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self._bm25 = bm25_retriever
        self._dense = dense_retriever
        self._bm25_weight = bm25_weight
        self._dense_weight = dense_weight

    def retrieve(self, query: SearchQuery) -> RetrievalResponse:
        started = time.perf_counter()

        # Pull Stage-1 candidate_k from both engines before fusing down to top_k
        stage1_query = query.model_copy(update={"top_k": query.candidate_k})
        bm25_resp = self._bm25.retrieve(stage1_query)
        dense_resp = self._dense.retrieve(stage1_query)

        unique_candidates = {
            hit.chunk.chunk_id for hit in (*bm25_resp.results, *dense_resp.results)
        }
        fused_hits = fuse_rrf(
            bm25_resp.results,
            dense_resp.results,
            rrf_k=query.rrf_k,
            top_k=query.top_k,
            bm25_weight=self._bm25_weight,
            dense_weight=self._dense_weight,
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.debug(
            "Hybrid RRF fused %d unique candidates -> top %d in %.2f ms",
            len(unique_candidates),
            len(fused_hits),
            elapsed_ms,
        )
        return RetrievalResponse(
            query=query.text,
            method=self.method,
            results=tuple(fused_hits),
            total_candidates_considered=len(unique_candidates),
            latency_ms=round(elapsed_ms, 3),
        )
