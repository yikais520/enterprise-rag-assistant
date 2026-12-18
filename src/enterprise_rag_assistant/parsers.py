"""Document parsers: Naive PDF (pypdf), Layout-Aware PDF (pdfplumber), and Markdown.

Comparing `NaivePdfParser` against `LayoutAwarePdfParser` makes PDF extraction
trade-offs concrete:
- Naive parsing dumps raw text streams: running headers/footers leak into body text,
  table columns scramble, and section hierarchy vanishes.
- Layout-aware parsing crops running margins, detects table bounding boxes to prevent
  duplicate text extraction, classifies headings/callouts/footnotes via typography,
  and maintains a live section breadcrumb stack across page breaks.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pdfplumber
from pypdf import PdfReader

from enterprise_rag_assistant.models import ElementType, ParsedDocument, ParsedElement

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\|[\s:\-|]+\|$")


class DocumentParser(Protocol):
    """Common interface for all document parsers."""

    parser_name: str

    def parse(self, file_path: Path, doc_id: str | None = None) -> ParsedDocument:
        """Parse a source file into a typed ParsedDocument."""
        ...


def _normalize_cell(value: str | None) -> str:
    """Clean embedded newlines and redundant whitespace inside a PDF table cell."""
    if not value:
        return ""
    return " ".join(value.split())


def _rows_to_markdown(rows: list[list[str]]) -> tuple[str, tuple[str, ...]]:
    """Convert cleaned 2D table rows into Markdown table syntax + header tuple."""
    if not rows:
        return "", ()
    headers = tuple(rows[0])
    col_count = len(headers)
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * col_count) + " |"
    body_lines = []
    for row in rows[1:]:
        padded = row + [""] * max(0, col_count - len(row))
        body_lines.append("| " + " | ".join(padded[:col_count]) + " |")
    markdown = "\n".join([header_line, separator_line, *body_lines])
    return markdown, headers


class NaivePdfParser:
    """Baseline PDF parser using raw pypdf text stream extraction.

    Intentionally preserves zero layout metadata (no header/footer stripping, no
    table awareness, no section path) so downstream chunking comparisons have an
    honest baseline.
    """

    parser_name: str = "pypdf_naive"

    def parse(self, file_path: Path, doc_id: str | None = None) -> ParsedDocument:
        """Extract raw text page-by-page using pypdf."""
        reader = PdfReader(str(file_path))
        resolved_doc_id = doc_id or file_path.stem
        elements: list[ParsedElement] = []
        raw_pages: list[str] = []

        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            raw_pages.append(text)
            elements.append(
                ParsedElement(
                    element_id=f"{resolved_doc_id}:naive:p{page_idx}",
                    element_type=ElementType.PARAGRAPH,
                    text=text,
                    page_number=page_idx,
                    section_path=(),
                )
            )

        raw_text = "\n\n".join(raw_pages)
        title = (
            reader.metadata.title
            if reader.metadata and reader.metadata.title
            else file_path.stem.replace("_", " ").title()
        )
        return ParsedDocument(
            doc_id=resolved_doc_id,
            source_file=file_path.name,
            title=str(title),
            parser_name=self.parser_name,
            page_count=max(1, len(reader.pages)),
            raw_text=raw_text or "(empty)",
            elements=tuple(elements),
        )


@dataclass(frozen=True)
class _PositionedLine:
    """A visual text line extracted from a PDF page with typography metrics."""

    top: float
    bottom: float
    text: str
    avg_font_size: float
    is_bold: bool
    is_italic: bool


@dataclass(frozen=True)
class _PositionedBlock:
    """Either a text block or a table placed in vertical reading order."""

    top: float
    element_type: ElementType
    text: str
    heading_level: int | None = None
    table_headers: tuple[str, ...] = ()


class LayoutAwarePdfParser:
    """Layout- and table-aware PDF parser built on pdfplumber coordinates.

    Pipeline per page:
    1. Crop out top/bottom running margins (headers & footers).
    2. Detect table bounding boxes and extract structured Markdown tables.
    3. Extract non-table words grouped into visual lines (excluding table bboxes so
       table cells are never duplicated as garbled prose).
    4. Classify visual blocks by font size/weight into headings, callouts, footnotes,
       and paragraphs, then merge with tables in top-to-bottom reading order.
    5. Track an active heading stack across pages so every element carries its exact
       `section_path` breadcrumb.
    """

    parser_name: str = "pdfplumber_layout"

    def __init__(
        self,
        header_margin_pt: float = 50.0,
        footer_margin_pt: float = 55.0,
        paragraph_gap_pt: float = 7.0,
    ) -> None:
        self._header_margin_pt = header_margin_pt
        self._footer_margin_pt = footer_margin_pt
        self._paragraph_gap_pt = paragraph_gap_pt

    def parse(self, file_path: Path, doc_id: str | None = None) -> ParsedDocument:
        """Parse a PDF into ordered, citation-ready ParsedElements."""
        resolved_doc_id = doc_id or file_path.stem
        elements: list[ParsedElement] = []
        raw_sections: list[str] = []
        section_stack: list[tuple[int, str]] = []
        detected_title: str | None = None
        element_counter = 0

        with pdfplumber.open(str(file_path)) as pdf:
            page_count = max(1, len(pdf.pages))

            for page_idx, page in enumerate(pdf.pages, start=1):
                body_top = min(self._header_margin_pt, page.height * 0.2)
                body_bottom = max(body_top + 10.0, page.height - self._footer_margin_pt)
                cropped = page.crop((0.0, body_top, page.width, body_bottom))

                blocks: list[_PositionedBlock] = []
                table_bboxes: list[tuple[float, float, float, float]] = []

                # 1. Extract tables + record bboxes to prevent prose duplication.
                for table in cropped.find_tables():
                    bbox = (
                        float(table.bbox[0]),
                        float(table.bbox[1]),
                        float(table.bbox[2]),
                        float(table.bbox[3]),
                    )
                    extracted = table.extract()
                    cleaned_rows = [
                        [_normalize_cell(cell) for cell in row]
                        for row in extracted
                        if any(_normalize_cell(cell) for cell in row)
                    ]
                    if not cleaned_rows:
                        continue
                    table_bboxes.append(bbox)
                    md_table, headers = _rows_to_markdown(cleaned_rows)
                    blocks.append(
                        _PositionedBlock(
                            top=bbox[1],
                            element_type=ElementType.TABLE,
                            text=md_table,
                            table_headers=headers,
                        )
                    )

                # 2. Extract non-table visual lines with font telemetry.
                lines = self._extract_non_table_lines(cropped, table_bboxes)
                blocks.extend(self._group_lines_into_blocks(lines))

                # 3. Sort all blocks top-to-bottom and attach live section breadcrumbs.
                blocks.sort(key=lambda b: b.top)
                for block in blocks:
                    if block.element_type == ElementType.HEADING:
                        assert block.heading_level is not None
                        if block.heading_level == 1 and detected_title is None:
                            if not re.match(r"^\d+\.", block.text):
                                detected_title = block.text
                                # Title sits outside numbered section hierarchy.
                                element_counter += 1
                                elements.append(
                                    ParsedElement(
                                        element_id=(
                                            f"{resolved_doc_id}:layout:"
                                            f"e{element_counter:04d}"
                                        ),
                                        element_type=ElementType.HEADING,
                                        text=block.text,
                                        page_number=page_idx,
                                        heading_level=1,
                                        section_path=(),
                                    )
                                )
                                raw_sections.append(block.text)
                                continue

                        # Update active section stack (pop same or deeper levels).
                        while (
                            section_stack
                            and section_stack[-1][0] >= block.heading_level
                        ):
                            section_stack.pop()
                        section_stack.append((block.heading_level, block.text))

                    current_path = tuple(title for _, title in section_stack)
                    element_counter += 1
                    elements.append(
                        ParsedElement(
                            element_id=(
                                f"{resolved_doc_id}:layout:e{element_counter:04d}"
                            ),
                            element_type=block.element_type,
                            text=block.text,
                            page_number=page_idx,
                            heading_level=block.heading_level,
                            section_path=current_path,
                            table_headers=block.table_headers,
                        )
                    )
                    raw_sections.append(block.text)

        title = detected_title or file_path.stem.replace("_", " ").title()
        return ParsedDocument(
            doc_id=resolved_doc_id,
            source_file=file_path.name,
            title=title,
            parser_name=self.parser_name,
            page_count=page_count,
            raw_text="\n\n".join(raw_sections) or "(empty)",
            elements=tuple(elements),
        )

    def _extract_non_table_lines(
        self,
        cropped_page: Any,
        table_bboxes: list[tuple[float, float, float, float]],
    ) -> list[_PositionedLine]:
        """Group words outside table bounding boxes into horizontal visual lines."""
        words: list[dict[str, Any]] = cropped_page.extract_words(
            extra_attrs=["fontname", "size"],
            keep_blank_chars=False,
            use_text_flow=False,
        )
        filtered_words = [
            w for w in words if not self._word_in_any_bbox(w, table_bboxes)
        ]
        if not filtered_words:
            return []

        filtered_words.sort(key=lambda w: (round(float(w["top"]), 1), float(w["x0"])))

        line_groups: list[list[dict[str, Any]]] = []
        for word in filtered_words:
            word_top = float(word["top"])
            if not line_groups:
                line_groups.append([word])
                continue
            prev_top = float(line_groups[-1][0]["top"])
            if abs(word_top - prev_top) <= 3.0:
                line_groups[-1].append(word)
            else:
                line_groups.append([word])

        lines: list[_PositionedLine] = []
        for group in line_groups:
            group.sort(key=lambda w: float(w["x0"]))
            text = " ".join(str(w["text"]) for w in group).strip()
            if not text:
                continue
            sizes = [float(w.get("size", 9.5)) for w in group]
            font_names = [str(w.get("fontname", "")) for w in group]
            bold_count = sum("Bold" in fn for fn in font_names)
            italic_count = sum(("Oblique" in fn or "Italic" in fn) for fn in font_names)
            lines.append(
                _PositionedLine(
                    top=min(float(w["top"]) for w in group),
                    bottom=max(float(w["bottom"]) for w in group),
                    text=text,
                    avg_font_size=sum(sizes) / len(sizes),
                    is_bold=bold_count >= (len(group) / 2),
                    is_italic=italic_count >= (len(group) / 2),
                )
            )
        return lines

    @staticmethod
    def _word_in_any_bbox(
        word: dict[str, Any],
        bboxes: list[tuple[float, float, float, float]],
    ) -> bool:
        """Return True if a word's center falls inside any detected table bbox."""
        cx = (float(word["x0"]) + float(word["x1"])) / 2.0
        cy = (float(word["top"]) + float(word["bottom"])) / 2.0
        for x0, top, x1, bottom in bboxes:
            if (x0 - 2.0) <= cx <= (x1 + 2.0) and (top - 2.0) <= cy <= (bottom + 2.0):
                return True
        return False

    def _classify_line(self, line: _PositionedLine) -> tuple[ElementType, int | None]:
        """Classify a visual line using typography and structural cues."""
        if line.avg_font_size >= 16.0 and line.is_bold:
            return ElementType.HEADING, 1
        if line.avg_font_size >= 13.0 and line.is_bold:
            return ElementType.HEADING, 1
        if line.avg_font_size >= 11.0 and line.is_bold:
            return ElementType.HEADING, 2
        if line.text.startswith(("*Footnote", "Effective Date:", "Note:")) or (
            line.avg_font_size <= 8.5 and line.is_italic
        ):
            return ElementType.FOOTNOTE, None
        if line.is_bold and (
            "WARNING" in line.text.upper()
            or "CRITICAL" in line.text.upper()
            or "COMPLIANCE" in line.text.upper()
        ):
            return ElementType.CALLOUT, None
        return ElementType.PARAGRAPH, None

    def _group_lines_into_blocks(
        self, lines: list[_PositionedLine]
    ) -> list[_PositionedBlock]:
        """Merge consecutive lines of the same semantic block into one block."""
        if not lines:
            return []

        blocks: list[_PositionedBlock] = []
        current_type, current_level = self._classify_line(lines[0])
        current_lines: list[_PositionedLine] = [lines[0]]

        for line in lines[1:]:
            line_type, line_level = self._classify_line(line)
            vertical_gap = line.top - current_lines[-1].bottom
            same_callout = (
                current_type == ElementType.CALLOUT
                and line.is_bold
                and vertical_gap <= self._paragraph_gap_pt
            )
            same_style = (
                line_type == current_type
                and line_level == current_level
                and current_type != ElementType.HEADING
                and vertical_gap <= self._paragraph_gap_pt
            )
            same_heading = (
                line_type == ElementType.HEADING
                and current_type == ElementType.HEADING
                and line_level == current_level
                and vertical_gap <= self._paragraph_gap_pt
            )

            if same_callout or same_style or same_heading:
                current_lines.append(line)
            else:
                blocks.append(
                    _PositionedBlock(
                        top=current_lines[0].top,
                        element_type=current_type,
                        text=" ".join(ln.text for ln in current_lines),
                        heading_level=current_level,
                    )
                )
                current_type, current_level = line_type, line_level
                current_lines = [line]

        blocks.append(
            _PositionedBlock(
                top=current_lines[0].top,
                element_type=current_type,
                text=" ".join(ln.text for ln in current_lines),
                heading_level=current_level,
            )
        )
        return blocks


class MarkdownStructureParser:
    """Structure-aware parser for Markdown SOPs (headings, tables, callouts)."""

    parser_name: str = "markdown_structure"

    def parse(self, file_path: Path, doc_id: str | None = None) -> ParsedDocument:
        """Parse a Markdown file into structured ParsedElements."""
        raw_text = file_path.read_text(encoding="utf-8").strip()
        resolved_doc_id = doc_id or file_path.stem
        lines = raw_text.splitlines()

        elements: list[ParsedElement] = []
        section_stack: list[tuple[int, str]] = []
        title: str | None = None
        idx = 0
        counter = 0

        while idx < len(lines):
            line = lines[idx].strip()
            if not line:
                idx += 1
                continue

            # 1. Headings (#, ##, ###)
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                if level == 1 and title is None:
                    title = heading_text
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, heading_text))
                counter += 1
                elements.append(
                    ParsedElement(
                        element_id=f"{resolved_doc_id}:md:e{counter:04d}",
                        element_type=ElementType.HEADING,
                        text=heading_text,
                        page_number=1,
                        heading_level=level,
                        section_path=tuple(t for _, t in section_stack),
                    )
                )
                idx += 1
                continue

            # 2. Markdown tables (contiguous pipe-delimited rows)
            if line.startswith("|") and line.endswith("|"):
                table_lines: list[str] = []
                while idx < len(lines):
                    candidate = lines[idx].strip()
                    if candidate.startswith("|") and candidate.endswith("|"):
                        table_lines.append(candidate)
                        idx += 1
                    else:
                        break
                parsed_rows = [
                    [cell.strip() for cell in row.strip("|").split("|")]
                    for row in table_lines
                    if not _TABLE_SEPARATOR_RE.match(row)
                ]
                md_table, headers = _rows_to_markdown(parsed_rows)
                counter += 1
                elements.append(
                    ParsedElement(
                        element_id=f"{resolved_doc_id}:md:e{counter:04d}",
                        element_type=ElementType.TABLE,
                        text=md_table,
                        page_number=1,
                        section_path=tuple(t for _, t in section_stack),
                        table_headers=headers,
                    )
                )
                continue

            # 3. Blockquote callouts (> ...)
            if line.startswith(">"):
                quote_lines: list[str] = []
                while idx < len(lines) and lines[idx].strip().startswith(">"):
                    quote_lines.append(lines[idx].strip().lstrip(">").strip())
                    idx += 1
                counter += 1
                elements.append(
                    ParsedElement(
                        element_id=f"{resolved_doc_id}:md:e{counter:04d}",
                        element_type=ElementType.CALLOUT,
                        text=" ".join(quote_lines),
                        page_number=1,
                        section_path=tuple(t for _, t in section_stack),
                    )
                )
                continue

            # 4. Bullet lists (- ... / * ...)
            if line.startswith(("- ", "* ")):
                list_lines: list[str] = []
                while idx < len(lines) and lines[idx].strip().startswith(("- ", "* ")):
                    list_lines.append(lines[idx].strip())
                    idx += 1
                counter += 1
                elements.append(
                    ParsedElement(
                        element_id=f"{resolved_doc_id}:md:e{counter:04d}",
                        element_type=ElementType.LIST_ITEM,
                        text="\n".join(list_lines),
                        page_number=1,
                        section_path=tuple(t for _, t in section_stack),
                    )
                )
                continue

            # 5. Regular prose paragraph (until blank line or special block)
            para_lines: list[str] = []
            while idx < len(lines):
                candidate = lines[idx].strip()
                if (
                    not candidate
                    or _HEADING_RE.match(candidate)
                    or candidate.startswith((">", "|", "- ", "* "))
                ):
                    break
                para_lines.append(candidate)
                idx += 1
            counter += 1
            elements.append(
                ParsedElement(
                    element_id=f"{resolved_doc_id}:md:e{counter:04d}",
                    element_type=ElementType.PARAGRAPH,
                    text=" ".join(para_lines),
                    page_number=1,
                    section_path=tuple(t for _, t in section_stack),
                )
            )

        return ParsedDocument(
            doc_id=resolved_doc_id,
            source_file=file_path.name,
            title=title or file_path.stem.replace("_", " ").title(),
            parser_name=self.parser_name,
            page_count=1,
            raw_text=raw_text,
            elements=tuple(elements),
        )
