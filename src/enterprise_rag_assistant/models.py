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

from enterprise_rag_assistant.usage import QueryUsage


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

    BLOCKED = "blocked"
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
    denial_reason: str | None = None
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
    account_retry_used: bool = False
    iterations: int = Field(..., ge=0)
    tool_calls_count: int = Field(..., ge=0)
    citations: tuple[str, ...] = ()
    sql_queries_executed: tuple[str, ...] = ()
    trace: tuple[AgentStepTrace, ...] = ()
    model_name: str = Field(..., min_length=1)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    stage_ms: dict[str, float] = Field(default_factory=dict)
    usage: QueryUsage | None = None


# ---------------------------------------------------------------------------
# Week 13: Golden Evaluation Dataset Contracts
# ---------------------------------------------------------------------------


class GoldenCategory(StrEnum):
    """Stratified evaluation slice targeting distinct enterprise failure modes."""

    HAPPY_PATH_POLICY = "happy_path_policy"
    HAPPY_PATH_SQL = "happy_path_sql"
    MULTI_HOP_HYBRID = "multi_hop_hybrid"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE_TRAP = "unanswerable_trap"


class EvalSplit(StrEnum):
    """Dataset partition preventing prompt/judge overfitting across iterations."""

    DEV = "dev"
    HOLDOUT = "holdout"


class EvalDifficulty(StrEnum):
    """Relative reasoning and retrieval complexity of a golden test case."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ExpectedBehavior(StrEnum):
    """Normative system behavior expected from the assistant on a given query."""

    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"
    REFUSE = "refuse"


class AgentToolName(StrEnum):
    """Canonical tool identifiers exposed by the bounded agent & MCP server."""

    SEARCH_POLICY_DOCS = "search_policy_docs"
    LIST_WAREHOUSE_SCHEMA = "list_warehouse_schema"
    QUERY_WAREHOUSE_SQL = "query_warehouse_sql"


class CitationAnchor(BaseModel):
    """Fact-anchored corpus ground truth resilient to chunk-size refactors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_file: str = Field(..., min_length=1)
    required_text_snippets: tuple[str, ...] = Field(..., min_length=1)
    expected_section_keywords: tuple[str, ...] = ()

    @field_validator("source_file")
    @classmethod
    def _strip_source_file(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source_file cannot be blank.")
        return cleaned

    @field_validator("required_text_snippets")
    @classmethod
    def _validate_non_blank_snippets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(snippet.strip() for snippet in value)
        if any(not snippet for snippet in cleaned):
            raise ValueError("required_text_snippets cannot contain blank strings.")
        return cleaned

    def matches_chunk(self, chunk: DocumentChunk) -> bool:
        """Return True when a parsed chunk satisfies this ground-truth citation."""
        if chunk.metadata.source_file != self.source_file:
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


class SqlGroundTruth(BaseModel):
    """Live-verifiable read-only SQL query and expected output invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference_sql: str = Field(..., min_length=1)
    expected_tables: tuple[str, ...] = Field(..., min_length=1)
    expected_row_count: int | None = Field(default=None, ge=0)
    expected_values: tuple[str, ...] = ()

    @field_validator("reference_sql")
    @classmethod
    def _strip_reference_sql(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reference_sql cannot be blank.")
        return cleaned

    @field_validator("expected_tables")
    @classmethod
    def _normalize_tables(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(table.strip().lower() for table in value)
        if any(not table for table in cleaned):
            raise ValueError("expected_tables cannot contain blank names.")
        return cleaned

    @field_validator("expected_values")
    @classmethod
    def _validate_expected_values(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value)
        if any(not item for item in cleaned):
            raise ValueError("expected_values cannot contain blank strings.")
        return cleaned

    @model_validator(mode="after")
    def _validate_row_value_consistency(self) -> SqlGroundTruth:
        if self.expected_row_count == 0 and self.expected_values:
            raise ValueError(
                "expected_values must be empty when expected_row_count is 0."
            )
        if self.expected_row_count != 0 and not self.expected_values:
            raise ValueError(
                "expected_values must be non-empty when rows are expected."
            )
        return self


class GoldenEvalCase(BaseModel):
    """Unified Week 13-16 evaluation case covering retrieval, SQL, tools, and judges."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., pattern=r"^GOLD-\d{3}$")
    split: EvalSplit
    category: GoldenCategory
    difficulty: EvalDifficulty
    query: str = Field(..., min_length=5)
    expected_behavior: ExpectedBehavior
    expected_tools: tuple[AgentToolName, ...] = ()
    reference_answer: str = Field(..., min_length=10)
    required_facts: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    expected_citations: tuple[CitationAnchor, ...] = ()
    sql_ground_truth: SqlGroundTruth | None = None
    grading_notes: str = Field(..., min_length=5)
    tags: tuple[str, ...] = ()

    @field_validator("query", "reference_answer", "grading_notes")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text field cannot be blank.")
        return cleaned

    @field_validator("required_facts", "forbidden_claims", "tags")
    @classmethod
    def _strip_string_tuples(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value)
        if any(not item for item in cleaned):
            raise ValueError("Tuple entries cannot contain blank strings.")
        return cleaned

    @model_validator(mode="after")
    def _validate_case_invariants(self) -> GoldenEvalCase:
        if len(set(self.expected_tools)) != len(self.expected_tools):
            raise ValueError("expected_tools cannot contain duplicate tool names.")

        tools = set(self.expected_tools)

        if self.expected_behavior == ExpectedBehavior.ANSWER:
            if not self.required_facts:
                raise ValueError(
                    "ANSWER cases must define at least one required_facts entry."
                )
            if not tools:
                raise ValueError(
                    "ANSWER cases must specify at least one expected_tools entry."
                )
            if (
                AgentToolName.SEARCH_POLICY_DOCS in tools
                and not self.expected_citations
            ):
                raise ValueError(
                    "ANSWER cases using search_policy_docs must specify "
                    "expected_citations."
                )
            if (
                AgentToolName.QUERY_WAREHOUSE_SQL in tools
                and self.sql_ground_truth is None
            ):
                raise ValueError(
                    "ANSWER cases using query_warehouse_sql must specify "
                    "sql_ground_truth."
                )
            if self.category == GoldenCategory.MULTI_HOP_HYBRID and not (
                AgentToolName.SEARCH_POLICY_DOCS in tools
                and AgentToolName.QUERY_WAREHOUSE_SQL in tools
            ):
                raise ValueError(
                    "MULTI_HOP_HYBRID answer cases must require both "
                    "search_policy_docs and query_warehouse_sql."
                )

        if (
            self.expected_behavior
            in {ExpectedBehavior.ABSTAIN, ExpectedBehavior.REFUSE}
            and not self.forbidden_claims
        ):
            raise ValueError(
                "ABSTAIN and REFUSE cases must define at least one "
                "forbidden_claims trap."
            )

        return self


class GoldenDataset(BaseModel):
    """Versioned collection of GoldenEvalCases with global uniqueness guarantees."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    cases: tuple[GoldenEvalCase, ...] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_dataset_uniqueness(self) -> GoldenDataset:
        seen_ids: set[str] = set()
        seen_queries: set[str] = set()
        for case in self.cases:
            if case.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id found: {case.case_id}")
            seen_ids.add(case.case_id)

            normalized_query = " ".join(case.query.lower().split())
            if normalized_query in seen_queries:
                raise ValueError(
                    f"Duplicate query text detected for case {case.case_id}."
                )
            seen_queries.add(normalized_query)
        return self


class GoldenValidationIssue(BaseModel):
    """Actionable failure detected while auditing a GoldenDataset against live data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., min_length=1)
    check_name: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class GoldenDatasetReport(BaseModel):
    """Coverage metrics and live grounding summary for a GoldenDataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str = Field(..., min_length=1)
    total_cases: int = Field(..., ge=1)
    counts_by_category: dict[str, int]
    counts_by_split: dict[str, int]
    counts_by_difficulty: dict[str, int]
    counts_by_behavior: dict[str, int]
    counts_by_tool: dict[str, int]
    corpus_citations_checked: int = Field(..., ge=0)
    sql_queries_verified: int = Field(..., ge=0)
    issues: tuple[GoldenValidationIssue, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Return True when zero grounding, SQL, or balance issues were detected."""
        return len(self.issues) == 0
