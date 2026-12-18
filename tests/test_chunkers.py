"""Tests for Recursive, Layout-Aware, and Semantic chunking strategies."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from enterprise_rag_assistant.chunkers import (
    LayoutAwareChunker,
    RecursiveChunker,
    SemanticChunker,
)
from enterprise_rag_assistant.corpus_generator import generate_all_corpus_files
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.models import (
    ElementType,
    ParsedDocument,
    ParsedElement,
)
from enterprise_rag_assistant.parsers import LayoutAwarePdfParser


class _ControlledTopicEmbedder:
    """Deterministic stub embedder returning orthogonal vectors per topic."""

    model_name = "stub-topic-embedder"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "outage" in lower or "tower" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "warehouse" in lower or "imei" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


def test_layout_aware_chunker_repeats_table_headers_and_attaches_footnotes(
    tmp_path: Path,
) -> None:
    pdf_path, _ = generate_all_corpus_files(tmp_path)
    doc = LayoutAwarePdfParser().parse(pdf_path)

    chunks = LayoutAwareChunker(max_chars=850).chunk(doc)
    table_chunks = [c for c in chunks if c.metadata.has_table]

    # Page 1 table + Page 2 table split into 2 header-bearing sub-tables = 3 chunks.
    assert len(table_chunks) >= 3
    for tc in table_chunks:
        assert "| Tier | Churn Band | Tenure Floor |" in tc.text
        assert "| --- | --- | --- |" in tc.text
        assert tc.text.startswith("Section: 2. Retention Offer Matrix")
        assert tc.metadata.section_path == (
            "2. Retention Offer Matrix and Credit Caps",
            "2.1 Q4 Master Bill Credit Matrix",
        )

    # Footnote immediately following Page 2 table stays paired with Prepaid/SMB rows.
    assert any(
        "*Footnote 1 (Prepaid)" in tc.text
        and ElementType.FOOTNOTE in tc.metadata.element_types
        for tc in table_chunks
    )


def test_recursive_chunker_produces_deterministic_overlapping_chunks(
    tmp_path: Path,
) -> None:
    pdf_path, _ = generate_all_corpus_files(tmp_path)
    doc = LayoutAwarePdfParser().parse(pdf_path)

    c1 = RecursiveChunker(max_chars=750, overlap_chars=80).chunk(doc)
    c2 = RecursiveChunker(max_chars=750, overlap_chars=80).chunk(doc)

    assert len(c1) > 10
    assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
    assert all(c.metadata.section_path == () for c in c1)


def test_semantic_chunker_local_valley_splits_exactly_at_topic_shifts() -> None:
    doc = ParsedDocument(
        doc_id="unheaded",
        source_file="field_notes.pdf",
        title="Field Notes",
        parser_name="test",
        page_count=1,
        raw_text="field notes",
        elements=(
            ParsedElement(
                element_id="e1",
                element_type=ElementType.PARAGRAPH,
                text="Macro tower outage exceeded four hours in the home ZIP code.",
                page_number=1,
                section_path=("3. Operational Scenarios",),
            ),
            ParsedElement(
                element_id="e2",
                element_type=ElementType.PARAGRAPH,
                text="Mass tower outage batch posts SMS confirmations automatically.",
                page_number=1,
                section_path=("3. Operational Scenarios",),
            ),
            ParsedElement(
                element_id="e3",
                element_type=ElementType.PARAGRAPH,
                text="Warehouse intake photos must verify handset condition carefully.",
                page_number=1,
                section_path=("3. Operational Scenarios",),
            ),
            ParsedElement(
                element_id="e4",
                element_type=ElementType.PARAGRAPH,
                text="Mismatched IMEI records require Assurant warranty verification.",
                page_number=1,
                section_path=("3. Operational Scenarios",),
            ),
            ParsedElement(
                element_id="e5",
                element_type=ElementType.PARAGRAPH,
                text="International maritime roaming bill shock caps courtesy rerates.",
                page_number=1,
                section_path=("3. Operational Scenarios",),
            ),
        ),
    )

    chunker = SemanticChunker(
        embedder=_ControlledTopicEmbedder(),
        breakpoint_mode="local_valley",
        max_chars=1400,
    )
    transitions = chunker.inspect_transitions(doc)
    assert [t.is_breakpoint for t in transitions] == [False, True, False, True]

    chunks = chunker.chunk(doc)
    assert len(chunks) == 3
    assert "Macro tower outage" in chunks[0].text
    assert "Mass tower outage" in chunks[0].text
    assert "Warehouse intake" in chunks[1].text and "Mismatched IMEI" in chunks[1].text
    assert "International maritime" in chunks[2].text


def test_semantic_chunker_percentile_mode_runs_offline_on_full_pdf(
    tmp_path: Path,
) -> None:
    pdf_path, _ = generate_all_corpus_files(tmp_path)
    doc = LayoutAwarePdfParser().parse(pdf_path)

    chunker = SemanticChunker(
        embedder=LocalLexicalEmbedder(),
        breakpoint_mode="percentile",
        breakpoint_percentile=70.0,
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 10
    assert any(c.metadata.has_table for c in chunks)
