"""Tests for naive vs. layout-aware PDF parsing and Markdown structure parsing."""

from __future__ import annotations

from pathlib import Path

from enterprise_rag_assistant.corpus_generator import generate_all_corpus_files
from enterprise_rag_assistant.models import ElementType
from enterprise_rag_assistant.parsers import (
    LayoutAwarePdfParser,
    MarkdownStructureParser,
    NaivePdfParser,
)


def test_naive_vs_layout_aware_pdf_parsing(tmp_path: Path) -> None:
    pdf_path, _ = generate_all_corpus_files(tmp_path)

    naive_doc = NaivePdfParser().parse(pdf_path)
    layout_doc = LayoutAwarePdfParser().parse(pdf_path)

    # Naive parser emits 1 untyped blob per page and leaks running headers/footers.
    assert naive_doc.page_count == 3
    assert len(naive_doc.elements) == 3
    assert all(e.section_path == () for e in naive_doc.elements)
    assert "CONFIDENTIAL — CONSUMER RETENTION OPERATIONS" in naive_doc.raw_text

    # Layout-aware parser crops running headers/footers and extracts rich structure.
    assert layout_doc.page_count == 3
    assert len(layout_doc.elements) > 20
    assert "CONFIDENTIAL — CONSUMER RETENTION OPERATIONS" not in layout_doc.raw_text
    assert "Do Not Distribute Externally" not in layout_doc.raw_text

    tables = [e for e in layout_doc.elements if e.element_type == ElementType.TABLE]
    assert len(tables) == 2  # Split across Page 1 and Page 2
    assert tables[0].page_number == 1
    assert tables[1].page_number == 2
    expected_headers = (
        "Tier",
        "Churn Band",
        "Tenure Floor",
        "Max Credit",
        "Promo Code",
        "Approval Level",
    )
    for table in tables:
        assert table.table_headers == expected_headers
        assert table.section_path == (
            "2. Retention Offer Matrix and Credit Caps",
            "2.1 Q4 Master Bill Credit Matrix",
        )

    callouts = [e for e in layout_doc.elements if e.element_type == ElementType.CALLOUT]
    assert len(callouts) == 1
    assert "FCC & TCPA" in callouts[0].text

    footnotes = [
        e for e in layout_doc.elements if e.element_type == ElementType.FOOTNOTE
    ]
    assert any("Prepaid retention credits" in fn.text for fn in footnotes)


def test_markdown_structure_parser_extracts_hierarchy_tables_and_callouts(
    tmp_path: Path,
) -> None:
    _, md_path = generate_all_corpus_files(tmp_path)
    md_doc = MarkdownStructureParser().parse(md_path)

    tables = [e for e in md_doc.elements if e.element_type == ElementType.TABLE]
    assert len(tables) == 2
    assert tables[0].table_headers[0] == "Severity"
    assert tables[1].table_headers[0] == "Reason Code"
    assert tables[0].section_path[-1] == "1.1 Escalation SLA Matrix"

    callouts = [e for e in md_doc.elements if e.element_type == ElementType.CALLOUT]
    assert len(callouts) == 1
    assert "SEV-1 Regulatory Escalations" in callouts[0].text

    lists = [e for e in md_doc.elements if e.element_type == ElementType.LIST_ITEM]
    assert len(lists) == 1
    assert "PROMO_ENROLL_DT" in lists[0].text
