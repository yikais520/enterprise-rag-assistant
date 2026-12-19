"""Typed Pydantic v2 data contracts for document parsing, chunking, and citations.

Why design contracts before parsers or chunkers?
In production RAG, the boundary between Parsing -> Chunking -> Indexing -> Retrieval
is where source citations and structural context silently vanish. Enforcing strict,
immutable schemas here guarantees every downstream chunk knows its exact source file,
page range, section hierarchy, and content hash.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ElementType(StrEnum):
    """Structural role of a parsed block inside a document."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    CALLOUT = "callout"
    LIST_ITEM = "list_item"
    FOOTNOTE = "footnote"


class ChunkingStrategy(StrEnum):
    """Chunking algorithm used to produce a DocumentChunk."""

    RECURSIVE = "recursive"
    LAYOUT_AWARE = "layout_aware"
    SEMANTIC = "semantic"


class RetrievalMethod(StrEnum):
    """Retrieval pipeline stage/strategy used to rank document chunks."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID_RRF = "hybrid_rrf"
    HYBRID_RERANK = "hybrid_rerank"


class QueryCategory(StrEnum):
    """Eval query slice used to diagnose where sparse vs. dense vs. rerank wins."""

    EXACT_CODE = "exact_code"
    SEMANTIC = "semantic"
    TABLE_LOOKUP = "table_lookup"
    POLICY_EXCEPTION = "policy_exception"


class ParsedElement(BaseModel):
    """A single structural block extracted from a document (heading, paragraph, table).

    Layout-aware parsers emit rich ParsedElement sequences preserving page numbers,
    heading levels, section breadcrumbs, and table headers. Naive parsers typically
    collapse everything into a few giant PARAGRAPH blobs—making the loss explicit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    element_id: str = Field(..., min_length=1)
    element_type: ElementType
    text: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    heading_level: int | None = Field(default=None, ge=1, le=6)
    section_path: tuple[str, ...] = Field(default=())
    table_headers: tuple[str, ...] = Field(default=())

    @model_validator(mode="after")
    def _validate_element_semantics(self) -> ParsedElement:
        if self.element_type == ElementType.HEADING and self.heading_level is None:
            raise ValueError("HEADING elements must specify heading_level (1-6).")
        if self.element_type != ElementType.HEADING and self.heading_level is not None:
            raise ValueError("Only HEADING elements may specify heading_level.")
        return self


class ParsedDocument(BaseModel):
    """Structured output produced by any document parser."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    parser_name: str = Field(..., min_length=1)
    page_count: int = Field(..., ge=1)
    raw_text: str = Field(..., min_length=1)
    elements: tuple[ParsedElement, ...] = Field(default=())


class ChunkMetadata(BaseModel):
    """Citation and diagnostic provenance attached to every chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    doc_title: str = Field(..., min_length=1)
    strategy: ChunkingStrategy
    chunk_index: int = Field(..., ge=0)
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    section_path: tuple[str, ...] = Field(default=())
    element_types: tuple[ElementType, ...] = Field(default=())
    has_table: bool = False
    token_estimate: int = Field(..., ge=1)
    char_count: int = Field(..., ge=1)
    content_hash: str = Field(..., min_length=16, max_length=64)

    @model_validator(mode="after")
    def _validate_page_order(self) -> ChunkMetadata:
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start.")
        return self


class DocumentChunk(BaseModel):
    """An indexable text unit paired with immutable citation metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: ChunkMetadata

    def format_citation(self) -> str:
        """Render a human-readable citation string for grounded RAG answers."""
        pages = (
            f"p. {self.metadata.page_start}"
            if self.metadata.page_start == self.metadata.page_end
            else f"pp. {self.metadata.page_start}-{self.metadata.page_end}"
        )
        if self.metadata.section_path:
            section = " > ".join(self.metadata.section_path)
            return f"[{self.metadata.source_file}, {pages}, {section}]"
        return f"[{self.metadata.source_file}, {pages}]"


def compute_content_hash(text: str) -> str:
    """Return a deterministic SHA-256 hex digest for idempotent chunk indexing."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Fast, offline token count approximation (~4 chars per token, min 1).

    Good enough for chunking budgets and trade-off comparisons without requiring
    networked tokenizer downloads. Swap in tiktoken/model-specific counters when
    enforcing hard context-window limits in production.
    """
    return max(1, (len(text) + 3) // 4)


def make_chunk_id(
    doc_id: str,
    strategy: ChunkingStrategy,
    chunk_index: int,
    content_hash: str,
) -> str:
    """Build a deterministic, collision-resistant chunk ID for database upserts."""
    return f"{doc_id}:{strategy.value}:{chunk_index:04d}:{content_hash[:8]}"


class IndexedChunk(BaseModel):
    """A DocumentChunk paired with its L2-normalized dense embedding for storage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: DocumentChunk
    embedding: tuple[float, ...] = Field(..., min_length=1)
    embedding_model: str = Field(..., min_length=1)


class SearchFilters(BaseModel):
    """Metadata pre-filters applied identically in memory and SQL WHERE clauses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_files: tuple[str, ...] = ()
    doc_ids: tuple[str, ...] = ()
    has_table: bool | None = None
    section_prefix: str | None = None
    min_page: int | None = Field(default=None, ge=1)
    max_page: int | None = Field(default=None, ge=1)

    @field_validator("section_prefix")
    @classmethod
    def _strip_section_prefix(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> SearchFilters:
        if (
            self.min_page is not None
            and self.max_page is not None
            and self.max_page < self.min_page
        ):
            raise ValueError("max_page must be >= min_page.")
        return self


class SearchQuery(BaseModel):
    """Validated retrieval request for single-stage or two-stage search."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=15, ge=1, le=100)
    method: RetrievalMethod = RetrievalMethod.HYBRID_RERANK
    filters: SearchFilters = Field(default_factory=SearchFilters)
    rrf_k: int = Field(default=60, ge=1, le=200)

    @field_validator("text")
    @classmethod
    def _strip_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query text cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def _validate_candidate_pool(self) -> SearchQuery:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k.")
        return self


class StageScores(BaseModel):
    """Per-stage diagnostic scores showing why a chunk reached its final rank."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bm25_score: float | None = None
    bm25_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    dense_rank: int | None = Field(default=None, ge=1)
    rrf_score: float | None = None
    rerank_score: float | None = None


class RetrievedChunk(BaseModel):
    """A single ranked retrieval hit with citation and per-stage score trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: DocumentChunk
    rank: int = Field(..., ge=1)
    score: float
    citation: str = Field(..., min_length=1)
    stage_scores: StageScores = Field(default_factory=StageScores)

    @classmethod
    def from_chunk(
        cls,
        chunk: DocumentChunk,
        *,
        rank: int,
        score: float,
        stage_scores: StageScores | None = None,
    ) -> RetrievedChunk:
        """Build a RetrievedChunk using the chunk's canonical formatted citation."""
        return cls(
            chunk=chunk,
            rank=rank,
            score=score,
            citation=chunk.format_citation(),
            stage_scores=stage_scores or StageScores(),
        )


class RetrievalResponse(BaseModel):
    """Structured output returned by any retriever or reranking pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(..., min_length=1)
    method: RetrievalMethod
    results: tuple[RetrievedChunk, ...] = ()
    total_candidates_considered: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class RetrievalEvalCase(BaseModel):
    """Ground-truth retrieval test case anchored on factual snippets, not chunk IDs.

    Matching on `(expected_source_file, required_text_snippets)` keeps the eval set
    stable across chunk-size changes and storage backends (in-memory vs. pgvector).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    category: QueryCategory
    expected_source_file: str = Field(..., min_length=1)
    required_text_snippets: tuple[str, ...] = Field(..., min_length=1)
    expected_section_keywords: tuple[str, ...] = ()
    notes: str = ""

    def matches_chunk(self, chunk: DocumentChunk) -> bool:
        """Return True if a chunk contains the required ground-truth facts."""
        if chunk.metadata.source_file != self.expected_source_file:
            return False
        haystack = chunk.text.lower()
        if not all(
            snippet.lower() in haystack for snippet in self.required_text_snippets
        ):
            return False
        if self.expected_section_keywords:
            section_text = " > ".join(chunk.metadata.section_path).lower()
            if not any(
                kw.lower() in section_text or kw.lower() in haystack
                for kw in self.expected_section_keywords
            ):
                return False
        return True


class QueryEvalResult(BaseModel):
    """Per-query retrieval quality metrics computed before any LLM generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., min_length=1)
    category: QueryCategory
    method: RetrievalMethod
    k: int = Field(..., ge=1)
    hit_at_k: bool
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    reciprocal_rank: float = Field(..., ge=0.0, le=1.0)
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0)
    first_relevant_rank: int | None = Field(default=None, ge=1)
    latency_ms: float = Field(..., ge=0.0)
    top_citations: tuple[str, ...] = ()


class RetrievalBenchmarkSummary(BaseModel):
    """Aggregated retrieval evaluation metrics across all queries for one method."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: RetrievalMethod
    k: int = Field(..., ge=1)
    total_queries: int = Field(..., ge=1)
    hit_rate_at_k: float = Field(..., ge=0.0, le=1.0)
    mean_recall_at_k: float = Field(..., ge=0.0, le=1.0)
    mean_precision_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr: float = Field(..., ge=0.0, le=1.0)
    mean_ndcg_at_k: float = Field(..., ge=0.0, le=1.0)
    avg_latency_ms: float = Field(..., ge=0.0)


class AgentStopReason(StrEnum):
    """Deterministic termination cause for a bounded agent execution loop."""

    COMPLETED = "completed"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"
    MAX_TOOL_CALLS_REACHED = "max_tool_calls_reached"
    LOOP_DETECTED_FALLBACK = "loop_detected_fallback"
    LLM_ERROR_FALLBACK = "llm_error_fallback"


class ToolDefinition(BaseModel):
    """Strict JSON-schema tool declaration exposed to a tool-calling LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    parameters_schema: dict[str, Any]


class ToolCallRequest(BaseModel):
    """A single structured tool invocation requested by the LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class ToolExecutionResult(BaseModel):
    """Auditable outcome of executing one tool call inside the control loop."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1)
    ok: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class SqlValidationResult(BaseModel):
    """Validated, read-only SQL query produced by AST safety inspection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_sql: str = Field(..., min_length=1)
    sanitized_sql: str = Field(..., min_length=1)
    referenced_tables: tuple[str, ...] = ()
    limit_applied: int = Field(..., ge=1)


class SqlQueryResult(BaseModel):
    """Bounded tabular rows returned by a safe read-only warehouse query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    executed_sql: str = Field(..., min_length=1)
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class AgentStepTrace(BaseModel):
    """One iteration of the bounded agent control loop for observability & audits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    iteration: int = Field(..., ge=1)
    thought: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()
    tool_results: tuple[ToolExecutionResult, ...] = ()
    assistant_message: str | None = None


class AgentResponse(BaseModel):
    """Final grounded answer returned by the Week 11 tool-calling agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    stop_reason: AgentStopReason
    fallback_used: bool = False
    iterations: int = Field(..., ge=0)
    tool_calls_count: int = Field(..., ge=0)
    citations: tuple[str, ...] = ()
    sql_queries_executed: tuple[str, ...] = ()
    trace: tuple[AgentStepTrace, ...] = ()
    model_name: str = Field(..., min_length=1)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
