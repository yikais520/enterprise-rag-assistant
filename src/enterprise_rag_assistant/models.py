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

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
