"""Unit tests for Pydantic v2 parsing & chunking data contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from enterprise_rag_assistant.models import (
    ChunkingStrategy,
    ChunkMetadata,
    DocumentChunk,
    ElementType,
    IndexedChunk,
    ParsedElement,
    QueryCategory,
    RetrievalEvalCase,
    RetrievalMethod,
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
    StageScores,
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


def test_search_query_and_filters_validation() -> None:
    query = SearchQuery(
        text="  What triggers RC-TRADE-VAL?  ",
        top_k=5,
        candidate_k=15,
        method=RetrievalMethod.HYBRID_RERANK,
        filters=SearchFilters(
            source_files=("billing_escalation_sop.md",),
            section_prefix="  2. CRM Reason Code  ",
            min_page=1,
            max_page=2,
        ),
    )
    assert query.text == "What triggers RC-TRADE-VAL?"
    assert query.filters.section_prefix == "2. CRM Reason Code"

    with pytest.raises(ValidationError, match="blank"):
        SearchQuery(text="   ")

    with pytest.raises(ValidationError, match="candidate_k"):
        SearchQuery(text="valid", top_k=10, candidate_k=5)

    with pytest.raises(ValidationError, match="max_page"):
        SearchFilters(min_page=3, max_page=1)


def test_retrieved_chunk_and_eval_case_matching() -> None:
    text = (
        "| `RC-TRADE-VAL` | Warehouse handset condition downgrade "
        "| Photo audit + `REV-LOG-ADJ` up to $400 | Yes (if >$200) |"
    )
    digest = compute_content_hash(text)
    chunk = DocumentChunk(
        chunk_id=make_chunk_id("sop", ChunkingStrategy.LAYOUT_AWARE, 4, digest),
        text=text,
        metadata=ChunkMetadata(
            doc_id="sop",
            source_file="billing_escalation_sop.md",
            doc_title="Billing Escalation SOP",
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=4,
            page_start=1,
            page_end=1,
            section_path=("2. CRM Reason Code Mapping",),
            element_types=(ElementType.TABLE,),
            has_table=True,
            token_estimate=estimate_tokens(text),
            char_count=len(text),
            content_hash=digest,
        ),
    )

    indexed = IndexedChunk(
        chunk=chunk,
        embedding=(0.6, 0.8),
        embedding_model="gemini-embedding-001",
    )
    assert len(indexed.embedding) == 2

    hit = RetrievedChunk.from_chunk(
        chunk,
        rank=1,
        score=0.94,
        stage_scores=StageScores(
            bm25_rank=1,
            dense_rank=2,
            rrf_score=0.032,
            rerank_score=0.94,
        ),
    )
    assert (
        hit.citation
        == "[billing_escalation_sop.md, p. 1, 2. CRM Reason Code Mapping]"
    )
    assert hit.stage_scores.bm25_rank == 1

    eval_case = RetrievalEvalCase(
        case_id="code_trade_val",
        query="What adjustment code applies for RC-TRADE-VAL?",
        category=QueryCategory.EXACT_CODE,
        expected_source_file="billing_escalation_sop.md",
        required_text_snippets=("RC-TRADE-VAL", "REV-LOG-ADJ"),
        expected_section_keywords=("Reason Code",),
    )
    assert eval_case.matches_chunk(chunk) is True

    wrong_source_case = eval_case.model_copy(
        update={"expected_source_file": "q4_retention_policy_playbook.pdf"}
    )
    assert wrong_source_case.matches_chunk(chunk) is False

    missing_snippet_case = eval_case.model_copy(
        update={"required_text_snippets": ("RC-TRADE-VAL", "NON-EXISTENT-CODE")}
    )
    assert missing_snippet_case.matches_chunk(chunk) is False
