"""Empirical trade-off benchmark comparing parsing + chunking pipelines.

Evaluates every strategy across objective RAG ingestion quality metrics:
- Chunk count & token distribution (min / avg / max)
- Section citation coverage (% of chunks with non-empty `section_path`)
- Intact table rate (% of table-bearing chunks keeping valid Markdown headers)
- Running header/footer leaks (PDF boilerplate leaking into indexed chunks)
- Chopped boundary count (chunks starting mid-word from blind character overlap)
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from enterprise_rag_assistant.chunkers import (
    LayoutAwareChunker,
    RecursiveChunker,
    SemanticChunker,
)
from enterprise_rag_assistant.embeddings import Embedder, LocalLexicalEmbedder
from enterprise_rag_assistant.models import DocumentChunk
from enterprise_rag_assistant.parsers import (
    LayoutAwarePdfParser,
    MarkdownStructureParser,
    NaivePdfParser,
)

_RUNNING_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "CONFIDENTIAL — CONSUMER RETENTION OPERATIONS",
    "Internal Policy Playbook — Do Not Distribute Externally",
)
_FLATTENED_PDF_TABLE_ROW_RE = re.compile(
    r"(?:Platinum|Gold|Silver|Bronze|Prepaid|SMB-Flex)\s+(?:Critical|High|Medium|Low)"
)
_PIPE_ROW_RE = re.compile(r"^\|.+\|$", re.MULTILINE)
_MD_TABLE_SEP_RE = re.compile(r"^\|\s*[:\-]+(\s*\|\s*[:\-]+)+\s*\|$", re.MULTILINE)
_CHOPPED_START_RE = re.compile(r"^[a-z]{1,8}(?:\s|\|)")


class BenchmarkRow(BaseModel):
    """Summary metrics for one (document, parser, chunker) pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document: str
    pipeline: str
    embedder: str | None = None
    chunk_count: int = Field(..., ge=0)
    min_tokens: int = Field(..., ge=0)
    avg_tokens: float = Field(..., ge=0.0)
    max_tokens: int = Field(..., ge=0)
    section_citation_pct: float = Field(..., ge=0.0, le=100.0)
    table_chunks: int = Field(..., ge=0)
    intact_table_pct: float = Field(..., ge=0.0, le=100.0)
    header_footer_leaks: int = Field(..., ge=0)
    chopped_starts: int = Field(..., ge=0)


def _contains_table_data(chunk: DocumentChunk) -> bool:
    if chunk.metadata.has_table:
        return True
    if _PIPE_ROW_RE.search(chunk.text):
        return True
    return bool(_FLATTENED_PDF_TABLE_ROW_RE.search(chunk.text))


def _is_intact_markdown_table(chunk: DocumentChunk) -> bool:
    """True if table chunk has a valid Markdown header + separator and clean start."""
    lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
    if not lines:
        return False
    if _CHOPPED_START_RE.match(lines[0]):
        return False

    for idx, line in enumerate(lines):
        if _MD_TABLE_SEP_RE.match(line) and idx >= 1:
            header_line = lines[idx - 1]
            if header_line.startswith("|") and header_line.endswith("|"):
                return True
    return False


def _starts_chopped(chunk: DocumentChunk) -> bool:
    """Detect chunks beginning mid-word due to blind character overlap slicing."""
    first_line = chunk.text.lstrip().splitlines()[0] if chunk.text.strip() else ""
    return bool(_CHOPPED_START_RE.match(first_line))


def _has_running_boilerplate(chunk: DocumentChunk) -> bool:
    return any(marker in chunk.text for marker in _RUNNING_BOILERPLATE_MARKERS)


def evaluate_chunks(
    document: str,
    pipeline: str,
    chunks: list[DocumentChunk],
    embedder_name: str | None = None,
) -> BenchmarkRow:
    """Compute objective quality diagnostics for a list of DocumentChunks."""
    if not chunks:
        return BenchmarkRow(
            document=document,
            pipeline=pipeline,
            embedder=embedder_name,
            chunk_count=0,
            min_tokens=0,
            avg_tokens=0.0,
            max_tokens=0,
            section_citation_pct=0.0,
            table_chunks=0,
            intact_table_pct=0.0,
            header_footer_leaks=0,
            chopped_starts=0,
        )

    tokens = [c.metadata.token_estimate for c in chunks]
    cited = sum(1 for c in chunks if len(c.metadata.section_path) > 0)
    table_chunks = [c for c in chunks if _contains_table_data(c)]
    intact_tables = sum(1 for c in table_chunks if _is_intact_markdown_table(c))
    leaks = sum(1 for c in chunks if _has_running_boilerplate(c))
    chopped = sum(1 for c in chunks if _starts_chopped(c))

    intact_pct = (
        100.0 * intact_tables / len(table_chunks) if table_chunks else 100.0
    )

    return BenchmarkRow(
        document=document,
        pipeline=pipeline,
        embedder=embedder_name,
        chunk_count=len(chunks),
        min_tokens=min(tokens),
        avg_tokens=round(sum(tokens) / len(tokens), 1),
        max_tokens=max(tokens),
        section_citation_pct=round(100.0 * cited / len(chunks), 1),
        table_chunks=len(table_chunks),
        intact_table_pct=round(intact_pct, 1),
        header_footer_leaks=leaks,
        chopped_starts=chopped,
    )


def run_benchmark_suite(
    pdf_path: Path,
    markdown_path: Path,
    embedder: Embedder | None = None,
) -> list[BenchmarkRow]:
    """Run all parsing + chunking combinations across the PDF and Markdown corpus."""
    active_embedder: Embedder = embedder or LocalLexicalEmbedder()

    naive_pdf_doc = NaivePdfParser().parse(pdf_path)
    layout_pdf_doc = LayoutAwarePdfParser().parse(pdf_path)
    md_doc = MarkdownStructureParser().parse(markdown_path)

    recursive = RecursiveChunker(max_chars=750, overlap_chars=80)
    layout_chunker = LayoutAwareChunker(max_chars=850)
    semantic = SemanticChunker(
        embedder=active_embedder,
        breakpoint_mode="local_valley",
        max_chars=1400,
    )

    return [
        evaluate_chunks(
            pdf_path.name,
            "naive_pdf + recursive",
            recursive.chunk(naive_pdf_doc),
        ),
        evaluate_chunks(
            pdf_path.name,
            "layout_pdf + recursive",
            recursive.chunk(layout_pdf_doc),
        ),
        evaluate_chunks(
            pdf_path.name,
            "layout_pdf + layout_aware",
            layout_chunker.chunk(layout_pdf_doc),
        ),
        evaluate_chunks(
            pdf_path.name,
            "layout_pdf + semantic",
            semantic.chunk(layout_pdf_doc),
            embedder_name=active_embedder.model_name,
        ),
        evaluate_chunks(
            markdown_path.name,
            "markdown + recursive",
            recursive.chunk(md_doc),
        ),
        evaluate_chunks(
            markdown_path.name,
            "markdown + layout_aware",
            layout_chunker.chunk(md_doc),
        ),
        evaluate_chunks(
            markdown_path.name,
            "markdown + semantic",
            semantic.chunk(md_doc),
            embedder_name=active_embedder.model_name,
        ),
    ]


def format_benchmark_markdown(rows: list[BenchmarkRow]) -> str:
    """Format benchmark results as a clean GitHub-Flavored Markdown table."""
    lines = [
        "| Document | Pipeline | Chunks | Tokens (min/avg/max) | Section Citations | "
        "Table Chunks | Intact Tables | Header/Footer Leaks | Chopped Starts |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        tok_range = f"{r.min_tokens} / {r.avg_tokens:.1f} / {r.max_tokens}"
        lines.append(
            f"| `{r.document}` | `{r.pipeline}` | {r.chunk_count} | {tok_range} | "
            f"{r.section_citation_pct:.1f}% | {r.table_chunks} | "
            f"{r.intact_table_pct:.1f}% | {r.header_footer_leaks} | "
            f"{r.chopped_starts} |"
        )
    return "\n".join(lines)
