"""Chunking strategies: Recursive, Layout-Aware, and Semantic (embedding-driven).

All three chunkers implement the `Chunker` protocol and emit immutable
`DocumentChunk` objects with full citation metadata so we can benchmark their
trade-offs apples-to-apples.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from enterprise_rag_assistant.embeddings import Embedder, cosine_similarity
from enterprise_rag_assistant.models import (
    ChunkingStrategy,
    ChunkMetadata,
    DocumentChunk,
    ElementType,
    ParsedDocument,
    ParsedElement,
    compute_content_hash,
    estimate_tokens,
    make_chunk_id,
)

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*])")
_DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class Chunker(Protocol):
    """Common interface for all chunking strategies."""

    strategy: ChunkingStrategy

    def chunk(self, doc: ParsedDocument) -> list[DocumentChunk]:
        """Split a ParsedDocument into citation-ready DocumentChunks."""
        ...


def _split_recursive_text(
    text: str,
    max_chars: int,
    separators: tuple[str, ...],
) -> list[str]:
    """Recursively split text on progressively finer separators until <= max_chars."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars or not separators:
        return [cleaned]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [cleaned[i : i + max_chars] for i in range(0, len(cleaned), max_chars)]

    if sep not in cleaned:
        return _split_recursive_text(cleaned, max_chars, remaining_seps)

    raw_pieces = cleaned.split(sep)
    pieces: list[str] = []
    for idx, piece in enumerate(raw_pieces):
        # Preserve period when splitting on ". " so sentences stay readable.
        suffix = "." if sep == ". " and idx < len(raw_pieces) - 1 else ""
        part = (piece + suffix).strip()
        if part:
            pieces.append(part)

    joiner = "\n\n" if sep == "\n\n" else ("\n" if sep == "\n" else " ")
    merged: list[str] = []
    current = ""

    for piece in pieces:
        if len(piece) > max_chars:
            if current:
                merged.append(current)
                current = ""
            merged.extend(_split_recursive_text(piece, max_chars, remaining_seps))
            continue

        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                merged.append(current)
            current = piece

    if current:
        merged.append(current)
    return merged


def _apply_overlap(chunks: list[str], overlap_chars: int) -> list[str]:
    """Prepend a tail snippet of chunk N-1 onto chunk N to soften hard splits."""
    if overlap_chars <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    for idx in range(1, len(chunks)):
        prev_tail = chunks[idx - 1][-overlap_chars:].lstrip()
        if prev_tail:
            overlapped.append(f"{prev_tail} {chunks[idx]}")
        else:
            overlapped.append(chunks[idx])
    return overlapped


def _looks_like_markdown_table(text: str) -> bool:
    """Detect whether a chunk contains pipe-delimited Markdown table rows."""
    pipe_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("|") and line.strip().endswith("|")
    ]
    return len(pipe_lines) >= 2


class RecursiveChunker:
    """Structure-blind baseline chunker (recursive character splitting + overlap).

    Fast and universal, but unaware of heading hierarchy or table row/header
    boundaries. Running this on a naive or layout-parsed doc demonstrates classic
    RAG failure modes: sliced tables, orphaned rows, and missing section headers.
    """

    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE

    def __init__(
        self,
        max_chars: int = 750,
        overlap_chars: int = 80,
        separators: tuple[str, ...] = _DEFAULT_SEPARATORS,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be > 0.")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError(
                "overlap_chars must satisfy 0 <= overlap_chars < max_chars."
            )
        self._max_chars = max_chars
        self._overlap_chars = overlap_chars
        self._separators = separators

    def chunk(self, doc: ParsedDocument) -> list[DocumentChunk]:
        """Split document text recursively, tracking approximate page spans."""
        # Build flat text while recording character span -> page number mapping.
        page_spans: list[tuple[int, int, int]] = []
        parts: list[str] = []
        cursor = 0

        if doc.elements:
            for elem in doc.elements:
                if parts:
                    cursor += 2  # "\n\n" separator
                start = cursor
                end = start + len(elem.text)
                page_spans.append((start, end, elem.page_number))
                parts.append(elem.text)
                cursor = end
            full_text = "\n\n".join(parts)
        else:
            full_text = doc.raw_text
            page_spans.append((0, len(full_text), 1))

        base_pieces = _split_recursive_text(
            full_text, self._max_chars, self._separators
        )
        # Locate each base piece's page range BEFORE adding overlap text.
        piece_pages: list[tuple[int, int]] = []
        search_pos = 0
        for piece in base_pieces:
            anchor = piece[: min(40, len(piece))]
            found = full_text.find(anchor, search_pos)
            if found == -1:
                found = max(0, search_pos)
            piece_end = found + len(piece)
            search_pos = max(search_pos, found + 1)
            piece_pages.append(self._resolve_page_range(found, piece_end, page_spans))

        final_texts = _apply_overlap(base_pieces, self._overlap_chars)
        chunks: list[DocumentChunk] = []

        for idx, text in enumerate(final_texts):
            page_start, page_end = piece_pages[idx]
            content_hash = compute_content_hash(text)
            has_table = _looks_like_markdown_table(text)
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(
                        doc.doc_id, self.strategy, idx, content_hash
                    ),
                    text=text,
                    metadata=ChunkMetadata(
                        doc_id=doc.doc_id,
                        source_file=doc.source_file,
                        doc_title=doc.title,
                        strategy=self.strategy,
                        chunk_index=idx,
                        page_start=page_start,
                        page_end=page_end,
                        section_path=(),
                        element_types=(
                            (ElementType.TABLE,)
                            if has_table
                            else (ElementType.PARAGRAPH,)
                        ),
                        has_table=has_table,
                        token_estimate=estimate_tokens(text),
                        char_count=len(text),
                        content_hash=content_hash,
                    ),
                )
            )
        return chunks

    @staticmethod
    def _resolve_page_range(
        start: int, end: int, page_spans: list[tuple[int, int, int]]
    ) -> tuple[int, int]:
        """Map a character range [start, end) back to covering PDF page numbers."""
        pages = [
            page_num
            for span_start, span_end, page_num in page_spans
            if span_end >= start and span_start <= end
        ]
        if not pages:
            return 1, 1
        return min(pages), max(pages)


class LayoutAwareChunker:
    """Structure-aware chunker operating on typed ParsedElements.

    Core invariants:
    1. Never mix elements from different `section_path` breadcrumbs in one chunk.
    2. Inject section breadcrumbs (`Section: A > B`) at the top of each chunk so
       embeddings and BM25 see full hierarchical context.
    3. Keep tables intact when they fit; when a table exceeds `max_chars`, split
       strictly between rows and REPEAT the Markdown header + separator on every
       sub-table so no row is ever orphaned from its column names.
    4. Attach an immediately following `FOOTNOTE` in the same section onto the
       preceding table chunk (within a small headroom tolerance) so financial/policy
       caveats stay grounded beside the table cells they modify.
    """

    strategy: ChunkingStrategy = ChunkingStrategy.LAYOUT_AWARE

    def __init__(
        self,
        max_chars: int = 850,
        footnote_headroom_ratio: float = 1.35,
    ) -> None:
        if max_chars <= 100:
            raise ValueError("max_chars must be > 100 for layout-aware chunking.")
        self._max_chars = max_chars
        self._footnote_headroom = int(max_chars * footnote_headroom_ratio)

    def chunk(self, doc: ParsedDocument) -> list[DocumentChunk]:
        """Build structure- and citation-preserving chunks from ParsedElements."""
        content_elements = [
            e for e in doc.elements if e.element_type != ElementType.HEADING
        ]
        if not content_elements:
            return []

        chunks: list[DocumentChunk] = []
        buffer_elems: list[ParsedElement] = []
        buffer_section: tuple[str, ...] = ()

        def flush_buffer() -> None:
            nonlocal buffer_elems
            if not buffer_elems:
                return
            self._emit_prose_group(doc, buffer_elems, chunks)
            buffer_elems = []

        idx = 0
        while idx < len(content_elements):
            elem = content_elements[idx]

            # Flush when section breadcrumb changes so topics never cross sections.
            if buffer_elems and elem.section_path != buffer_section:
                flush_buffer()

            # Tables get row-preserving handling (+ adjacent footnote pairing).
            if elem.element_type == ElementType.TABLE:
                flush_buffer()
                attached_footnote: ParsedElement | None = None
                if (
                    idx + 1 < len(content_elements)
                    and content_elements[idx + 1].element_type == ElementType.FOOTNOTE
                    and content_elements[idx + 1].section_path == elem.section_path
                ):
                    attached_footnote = content_elements[idx + 1]
                    idx += 1
                self._emit_table_element(doc, elem, attached_footnote, chunks)
                idx += 1
                continue

            # Check whether adding this element fits in the current buffer.
            header_prefix = self._format_section_prefix(elem.section_path)
            projected_body = "\n\n".join([*(e.text for e in buffer_elems), elem.text])
            projected_len = len(header_prefix) + len(projected_body)

            if buffer_elems and projected_len > self._max_chars:
                flush_buffer()

            buffer_section = elem.section_path
            buffer_elems.append(elem)
            idx += 1

        flush_buffer()
        return chunks

    @staticmethod
    def _format_section_prefix(section_path: tuple[str, ...]) -> str:
        """Build the contextual breadcrumb header prepended to every chunk."""
        if not section_path:
            return ""
        return f"Section: {' > '.join(section_path)}\n\n"

    def _emit_prose_group(
        self,
        doc: ParsedDocument,
        elems: list[ParsedElement],
        out: list[DocumentChunk],
    ) -> None:
        """Emit one or more chunks for a same-section prose/callout/list group."""
        section_path = elems[0].section_path
        prefix = self._format_section_prefix(section_path)
        body = "\n\n".join(e.text for e in elems)
        full_text = f"{prefix}{body}"
        page_start = min(e.page_number for e in elems)
        page_end = max(e.page_number for e in elems)
        elem_types = tuple(dict.fromkeys(e.element_type for e in elems))

        if len(full_text) <= self._max_chars:
            self._append_chunk(
                doc=doc,
                text=full_text,
                page_start=page_start,
                page_end=page_end,
                section_path=section_path,
                element_types=elem_types,
                has_table=False,
                out=out,
            )
            return

        # Oversized single element: split at sentence boundaries with breadcrumb.
        budget = max(120, self._max_chars - len(prefix))
        sentences = _SENTENCE_BOUNDARY_RE.split(body)
        current = ""
        for sent in sentences:
            candidate = f"{current} {sent}".strip() if current else sent.strip()
            if len(candidate) <= budget:
                current = candidate
            else:
                if current:
                    self._append_chunk(
                        doc=doc,
                        text=f"{prefix}{current}",
                        page_start=page_start,
                        page_end=page_end,
                        section_path=section_path,
                        element_types=elem_types,
                        has_table=False,
                        out=out,
                    )
                current = sent.strip()
        if current:
            self._append_chunk(
                doc=doc,
                text=f"{prefix}{current}",
                page_start=page_start,
                page_end=page_end,
                section_path=section_path,
                element_types=elem_types,
                has_table=False,
                out=out,
            )

    def _emit_table_element(
        self,
        doc: ParsedDocument,
        table_elem: ParsedElement,
        footnote_elem: ParsedElement | None,
        out: list[DocumentChunk],
    ) -> None:
        """Emit atomic or row-split Markdown tables, repeating headers on splits."""
        section_path = table_elem.section_path
        prefix = self._format_section_prefix(section_path)
        lines = [ln for ln in table_elem.text.splitlines() if ln.strip()]

        if len(lines) < 3:
            # Tiny/degenerate table: emit directly.
            body = table_elem.text
            if footnote_elem:
                body = f"{body}\n\n{footnote_elem.text}"
            self._append_chunk(
                doc=doc,
                text=f"{prefix}{body}",
                page_start=table_elem.page_number,
                page_end=(
                    footnote_elem.page_number
                    if footnote_elem
                    else table_elem.page_number
                ),
                section_path=section_path,
                element_types=(
                    (ElementType.TABLE, ElementType.FOOTNOTE)
                    if footnote_elem
                    else (ElementType.TABLE,)
                ),
                has_table=True,
                out=out,
            )
            return

        header_block = f"{lines[0]}\n{lines[1]}"
        data_rows = lines[2:]

        row_groups: list[list[str]] = []
        current_rows: list[str] = []
        base_len = len(prefix) + len(header_block) + 1

        for row in data_rows:
            projected = base_len + sum(len(r) + 1 for r in current_rows) + len(row)
            if current_rows and projected > self._max_chars:
                row_groups.append(current_rows)
                current_rows = [row]
            else:
                current_rows.append(row)
        if current_rows:
            row_groups.append(current_rows)

        for group_idx, rows in enumerate(row_groups):
            is_last_group = group_idx == len(row_groups) - 1
            table_chunk_body = f"{header_block}\n" + "\n".join(rows)
            elem_types: tuple[ElementType, ...] = (ElementType.TABLE,)
            page_end = table_elem.page_number

            # Pair an adjacent table footnote onto the final table chunk if within cap.
            if is_last_group and footnote_elem is not None:
                candidate = f"{prefix}{table_chunk_body}\n\n{footnote_elem.text}"
                if len(candidate) <= self._footnote_headroom:
                    table_chunk_body = f"{table_chunk_body}\n\n{footnote_elem.text}"
                    elem_types = (ElementType.TABLE, ElementType.FOOTNOTE)
                    page_end = max(page_end, footnote_elem.page_number)
                    footnote_elem = None  # consumed

            self._append_chunk(
                doc=doc,
                text=f"{prefix}{table_chunk_body}",
                page_start=table_elem.page_number,
                page_end=page_end,
                section_path=section_path,
                element_types=elem_types,
                has_table=True,
                out=out,
            )

        # If footnote was too large to attach cleanly, emit as its own section chunk.
        if footnote_elem is not None:
            self._append_chunk(
                doc=doc,
                text=f"{prefix}{footnote_elem.text}",
                page_start=footnote_elem.page_number,
                page_end=footnote_elem.page_number,
                section_path=section_path,
                element_types=(ElementType.FOOTNOTE,),
                has_table=False,
                out=out,
            )

    def _append_chunk(
        self,
        doc: ParsedDocument,
        text: str,
        page_start: int,
        page_end: int,
        section_path: tuple[str, ...],
        element_types: tuple[ElementType, ...],
        has_table: bool,
        out: list[DocumentChunk],
    ) -> None:
        idx = len(out)
        content_hash = compute_content_hash(text)
        out.append(
            DocumentChunk(
                chunk_id=make_chunk_id(doc.doc_id, self.strategy, idx, content_hash),
                text=text,
                metadata=ChunkMetadata(
                    doc_id=doc.doc_id,
                    source_file=doc.source_file,
                    doc_title=doc.title,
                    strategy=self.strategy,
                    chunk_index=idx,
                    page_start=page_start,
                    page_end=page_end,
                    section_path=section_path,
                    element_types=element_types,
                    has_table=has_table,
                    token_estimate=estimate_tokens(text),
                    char_count=len(text),
                    content_hash=content_hash,
                ),
            )
        )


@dataclass(frozen=True)
class SemanticTransition:
    """Diagnostic record of the embedding similarity between two adjacent units."""

    unit_index: int
    page_number: int
    section_path: tuple[str, ...]
    left_preview: str
    right_preview: str
    cosine_similarity: float
    cosine_distance: float
    threshold_distance: float
    is_breakpoint: bool


def _percentile(values: list[float], pct: float) -> float:
    """Compute a linear-interpolated percentile in [0, 100] without numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


class SemanticChunker:
    """Embedding-driven chunker that places boundaries at topic shifts.

    How it works:
    1. Non-table elements (paragraphs, callouts, lists, footnotes) are collected in
       reading order. Tables are kept atomic/row-safe (repeating headers if split)
       so tabular structure isn't destroyed by sentence splitting.
    2. Adjacent prose units are embedded via `embedder.embed_texts(...)`.
    3. We compute cosine distance `1.0 - cosine_similarity(u_i, u_{i+1})` for every
       consecutive prose pair.
    4. Any transition whose distance exceeds the `breakpoint_percentile` threshold
       (or drops below `min_similarity_floor`) triggers a semantic chunk boundary—
       even when an author forgot to insert subheadings (like PDF Section 3!).
    5. `max_chars` acts as a hard safety ceiling so single-topic passages never blow
       past embedding context budgets.
    """

    strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC

    def __init__(
        self,
        embedder: Embedder,
        breakpoint_mode: Literal["local_valley", "percentile"] = "local_valley",
        breakpoint_percentile: float = 65.0,
        min_valley_drop: float = 0.005,
        min_similarity_floor: float | None = None,
        max_chars: int = 1400,
    ) -> None:
        if not 0.0 <= breakpoint_percentile <= 100.0:
            raise ValueError("breakpoint_percentile must be in [0, 100].")
        if min_valley_drop < 0.0:
            raise ValueError("min_valley_drop must be >= 0.0.")
        if max_chars <= 150:
            raise ValueError("max_chars must be > 150.")
        self._embedder = embedder
        self._breakpoint_mode = breakpoint_mode
        self._breakpoint_percentile = breakpoint_percentile
        self._min_valley_drop = min_valley_drop
        self._min_similarity_floor = min_similarity_floor
        self._max_chars = max_chars
        self._table_helper = LayoutAwareChunker(max_chars=max_chars)

    def _detect_valley_indices(self, similarities: list[float]) -> set[int]:
        """Flag transitions that form local similarity troughs vs. neighbors.

        Handles embedding anisotropy (narrow similarity cones like [0.78, 0.88])
        where a global percentile cutoff misclassifies subtopics with different
        baseline cohesion.
        """
        valleys: set[int] = set()
        n = len(similarities)
        for i, sim in enumerate(similarities):
            if i == 0:
                continue
            prev_sim = similarities[i - 1]
            left_drop = prev_sim - sim
            if left_drop < self._min_valley_drop:
                continue
            # Either rebounds on the next step (classic V-trough) or drops at the end.
            if i == n - 1 or sim <= similarities[i + 1]:
                valleys.add(i)
        return valleys

    def inspect_transitions(
        self,
        doc: ParsedDocument,
        section_filter: str | None = None,
    ) -> list[SemanticTransition]:
        """Compute adjacent cosine similarities and breakpoints for diagnostics."""
        prose_units = self._collect_prose_units(doc, section_filter=section_filter)
        if len(prose_units) < 2:
            return []

        vectors = self._embedder.embed_texts([u.text for u in prose_units])
        similarities = [
            cosine_similarity(vectors[i], vectors[i + 1])
            for i in range(len(vectors) - 1)
        ]
        distances = [1.0 - sim for sim in similarities]
        threshold_dist = _percentile(distances, self._breakpoint_percentile)
        valley_indices = self._detect_valley_indices(similarities)

        transitions: list[SemanticTransition] = []
        for idx, (sim, dist) in enumerate(zip(similarities, distances, strict=True)):
            left = prose_units[idx]
            right = prose_units[idx + 1]
            crossed_section = left.section_path != right.section_path
            below_floor = (
                self._min_similarity_floor is not None
                and sim < self._min_similarity_floor
            )
            if self._breakpoint_mode == "local_valley":
                is_break = crossed_section or (idx in valley_indices) or below_floor
            else:
                is_break = crossed_section or dist >= threshold_dist or below_floor
            transitions.append(
                SemanticTransition(
                    unit_index=idx,
                    page_number=right.page_number,
                    section_path=right.section_path,
                    left_preview=left.text[:55].replace("\n", " "),
                    right_preview=right.text[:55].replace("\n", " "),
                    cosine_similarity=sim,
                    cosine_distance=dist,
                    threshold_distance=threshold_dist,
                    is_breakpoint=is_break,
                )
            )
        return transitions

    def chunk(self, doc: ParsedDocument) -> list[DocumentChunk]:
        """Chunk a document using embedding similarity breakpoints for prose."""
        content_elements = [
            e for e in doc.elements if e.element_type != ElementType.HEADING
        ]
        if not content_elements:
            return []

        # Embed all non-table elements in a single batched API call for efficiency.
        prose_indices = [
            i
            for i, elem in enumerate(content_elements)
            if elem.element_type != ElementType.TABLE
        ]
        prose_texts = [content_elements[i].text for i in prose_indices]
        prose_vectors = (
            self._embedder.embed_texts(prose_texts) if prose_texts else []
        )
        vector_by_pos: dict[int, list[float]] = {
            pos: vec
            for pos, vec in zip(prose_indices, prose_vectors, strict=True)
        }

        # Group contiguous same-section prose runs to compute semantic breakpoints.
        breakpoint_after: set[int] = set()
        run_positions: list[int] = []

        def evaluate_run(positions: list[int]) -> None:
            if len(positions) < 2:
                return
            sims = [
                cosine_similarity(
                    vector_by_pos[positions[i]], vector_by_pos[positions[i + 1]]
                )
                for i in range(len(positions) - 1)
            ]
            dists = [1.0 - s for s in sims]
            thresh = _percentile(dists, self._breakpoint_percentile)
            valleys = self._detect_valley_indices(sims)
            for i, (sim, dist) in enumerate(zip(sims, dists, strict=True)):
                below_floor = (
                    self._min_similarity_floor is not None
                    and sim < self._min_similarity_floor
                )
                hit = (
                    (i in valleys)
                    if self._breakpoint_mode == "local_valley"
                    else (dist >= thresh)
                )
                if hit or below_floor:
                    breakpoint_after.add(positions[i])

        for pos, elem in enumerate(content_elements):
            if elem.element_type == ElementType.TABLE:
                evaluate_run(run_positions)
                run_positions = []
                continue
            if (
                run_positions
                and content_elements[run_positions[-1]].section_path
                != elem.section_path
            ):
                evaluate_run(run_positions)
                run_positions = []
            run_positions.append(pos)
        evaluate_run(run_positions)

        chunks: list[DocumentChunk] = []
        buffer_elems: list[ParsedElement] = []

        def flush_prose() -> None:
            nonlocal buffer_elems
            if not buffer_elems:
                return
            self._emit_semantic_group(doc, buffer_elems, chunks)
            buffer_elems = []

        idx = 0
        while idx < len(content_elements):
            elem = content_elements[idx]

            # Preserve tables cleanly using header-repeating row splits.
            if elem.element_type == ElementType.TABLE:
                flush_prose()
                attached_footnote: ParsedElement | None = None
                if (
                    idx + 1 < len(content_elements)
                    and content_elements[idx + 1].element_type == ElementType.FOOTNOTE
                    and content_elements[idx + 1].section_path == elem.section_path
                ):
                    attached_footnote = content_elements[idx + 1]
                    idx += 1
                self._emit_table_as_semantic(doc, elem, attached_footnote, chunks)
                idx += 1
                continue

            if not buffer_elems:
                buffer_elems.append(elem)
                idx += 1
                continue

            prev_elem = buffer_elems[-1]
            # 1. Always split on explicit section heading transitions.
            if elem.section_path != prev_elem.section_path:
                flush_prose()
                buffer_elems.append(elem)
                idx += 1
                continue

            # 2. Check precomputed semantic breakpoint + max_chars safety cap.
            should_split = (idx - 1) in breakpoint_after
            prefix = LayoutAwareChunker._format_section_prefix(elem.section_path)
            projected = len(prefix) + len(
                "\n\n".join([*(e.text for e in buffer_elems), elem.text])
            )
            if should_split or projected > self._max_chars:
                flush_prose()

            buffer_elems.append(elem)
            idx += 1

        flush_prose()
        return chunks

    @staticmethod
    def _collect_prose_units(
        doc: ParsedDocument,
        section_filter: str | None = None,
    ) -> list[ParsedElement]:
        units: list[ParsedElement] = []
        for elem in doc.elements:
            if elem.element_type in (ElementType.HEADING, ElementType.TABLE):
                continue
            if section_filter is not None:
                joined = " > ".join(elem.section_path)
                if section_filter.lower() not in joined.lower():
                    continue
            units.append(elem)
        return units

    def _emit_table_as_semantic(
        self,
        doc: ParsedDocument,
        table_elem: ParsedElement,
        footnote_elem: ParsedElement | None,
        out: list[DocumentChunk],
    ) -> None:
        temp_chunks: list[DocumentChunk] = []
        self._table_helper._emit_table_element(
            doc, table_elem, footnote_elem, temp_chunks
        )
        for tc in temp_chunks:
            self._append_chunk(
                doc=doc,
                text=tc.text,
                page_start=tc.metadata.page_start,
                page_end=tc.metadata.page_end,
                section_path=tc.metadata.section_path,
                element_types=tc.metadata.element_types,
                has_table=tc.metadata.has_table,
                out=out,
            )

    def _emit_semantic_group(
        self,
        doc: ParsedDocument,
        elems: list[ParsedElement],
        out: list[DocumentChunk],
    ) -> None:
        section_path = elems[0].section_path
        prefix = LayoutAwareChunker._format_section_prefix(section_path)
        body = "\n\n".join(e.text for e in elems)
        full_text = f"{prefix}{body}"
        self._append_chunk(
            doc=doc,
            text=full_text,
            page_start=min(e.page_number for e in elems),
            page_end=max(e.page_number for e in elems),
            section_path=section_path,
            element_types=tuple(dict.fromkeys(e.element_type for e in elems)),
            has_table=False,
            out=out,
        )

    def _append_chunk(
        self,
        doc: ParsedDocument,
        text: str,
        page_start: int,
        page_end: int,
        section_path: tuple[str, ...],
        element_types: tuple[ElementType, ...],
        has_table: bool,
        out: list[DocumentChunk],
    ) -> None:
        idx = len(out)
        content_hash = compute_content_hash(text)
        out.append(
            DocumentChunk(
                chunk_id=make_chunk_id(doc.doc_id, self.strategy, idx, content_hash),
                text=text,
                metadata=ChunkMetadata(
                    doc_id=doc.doc_id,
                    source_file=doc.source_file,
                    doc_title=doc.title,
                    strategy=self.strategy,
                    chunk_index=idx,
                    page_start=page_start,
                    page_end=page_end,
                    section_path=section_path,
                    element_types=element_types,
                    has_table=has_table,
                    token_estimate=estimate_tokens(text),
                    char_count=len(text),
                    content_hash=content_hash,
                ),
            )
        )
