"""Unit tests for Pydantic v2 parsing & chunking data contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from enterprise_rag_assistant.models import (
    ChunkingStrategy,
    ChunkMetadata,
    DocumentChunk,
    ElementType,
    ParsedElement,
    compute_content_hash,
    estimate_tokens,
    make_chunk_id,
)


def test_parsed_element_requires_heading_level_only_for_headings() -> None:
    heading = ParsedElement(
        element_id="e1",
        element_type=ElementType.HEADING,
        text="1. Scope",
        page_number=1,
        heading_level=1,
    )
    assert heading.heading_level == 1

    with pytest.raises(ValidationError, match="heading_level"):
        ParsedElement(
            element_id="e2",
            element_type=ElementType.HEADING,
            text="Missing level",
            page_number=1,
        )

    with pytest.raises(ValidationError, match="Only HEADING"):
        ParsedElement(
            element_id="e3",
            element_type=ElementType.PARAGRAPH,
            text="Body paragraph",
            page_number=1,
            heading_level=2,
        )


def test_chunk_metadata_rejects_inverted_pages_and_extra_fields() -> None:
    digest = compute_content_hash("sample text")
    with pytest.raises(ValidationError, match="page_end"):
        ChunkMetadata(
            doc_id="doc1",
            source_file="policy.pdf",
            doc_title="Policy",
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=0,
            page_start=3,
            page_end=2,
            token_estimate=estimate_tokens("sample text"),
            char_count=11,
            content_hash=digest,
        )

    with pytest.raises(ValidationError):
        ChunkMetadata(
            doc_id="doc1",
            source_file="policy.pdf",
            doc_title="Policy",
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=0,
            page_start=1,
            page_end=1,
            token_estimate=3,
            char_count=11,
            content_hash=digest,
            unexpected_field="boom",  # type: ignore[call-arg]
        )


def test_document_chunk_format_citation_and_deterministic_id() -> None:
    text = "Exception: 90-day lookback applies."
    digest = compute_content_hash(text)
    cid_1 = make_chunk_id("playbook", ChunkingStrategy.LAYOUT_AWARE, 3, digest)
    cid_2 = make_chunk_id("playbook", ChunkingStrategy.LAYOUT_AWARE, 3, digest)
    assert cid_1 == cid_2

    single_page = DocumentChunk(
        chunk_id=cid_1,
        text=text,
        metadata=ChunkMetadata(
            doc_id="playbook",
            source_file="playbook.pdf",
            doc_title="Playbook",
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=3,
            page_start=1,
            page_end=1,
            section_path=("1. Scope", "1.2 Exceptions"),
            element_types=(ElementType.PARAGRAPH,),
            token_estimate=estimate_tokens(text),
            char_count=len(text),
            content_hash=digest,
        ),
    )
    assert (
        single_page.format_citation()
        == "[playbook.pdf, p. 1, 1. Scope > 1.2 Exceptions]"
    )

    multi_page = DocumentChunk(
        chunk_id=cid_1,
        text=text,
        metadata=single_page.metadata.model_copy(
            update={"page_start": 1, "page_end": 2, "section_path": ()}
        ),
    )
    assert multi_page.format_citation() == "[playbook.pdf, pp. 1-2]"
