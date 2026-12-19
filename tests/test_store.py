"""Unit and optional Postgres integration tests for ChunkStore backends."""

from __future__ import annotations

import os

import pytest

from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.models import (
    ChunkingStrategy,
    ChunkMetadata,
    DocumentChunk,
    ElementType,
    SearchFilters,
    compute_content_hash,
    estimate_tokens,
    make_chunk_id,
)
from enterprise_rag_assistant.store import (
    InMemoryChunkStore,
    PostgresChunkStore,
    build_sql_where_clause,
    index_chunks,
    matches_filters,
)


def _make_chunk(
    *,
    doc_id: str,
    source_file: str,
    chunk_index: int,
    text: str,
    page_start: int = 1,
    page_end: int = 1,
    section_path: tuple[str, ...] = (),
    has_table: bool = False,
) -> DocumentChunk:
    digest = compute_content_hash(text)
    return DocumentChunk(
        chunk_id=make_chunk_id(
            doc_id, ChunkingStrategy.LAYOUT_AWARE, chunk_index, digest
        ),
        text=text,
        metadata=ChunkMetadata(
            doc_id=doc_id,
            source_file=source_file,
            doc_title=doc_id,
            strategy=ChunkingStrategy.LAYOUT_AWARE,
            chunk_index=chunk_index,
            page_start=page_start,
            page_end=page_end,
            section_path=section_path,
            element_types=(ElementType.TABLE if has_table else ElementType.PARAGRAPH,),
            has_table=has_table,
            token_estimate=estimate_tokens(text),
            char_count=len(text),
            content_hash=digest,
        ),
    )


def test_in_memory_store_upsert_filters_and_search() -> None:
    embedder = LocalLexicalEmbedder(dimensions=768)
    store = InMemoryChunkStore()

    c1 = _make_chunk(
        doc_id="sop",
        source_file="billing_escalation_sop.md",
        chunk_index=0,
        text=(
            "Reason code RC-TRADE-VAL uses REV-LOG-ADJ up to $400 "
            "for warehouse disputes."
        ),
        page_start=1,
        page_end=1,
        section_path=("2. CRM Reason Code Mapping",),
        has_table=True,
    )
    c2 = _make_chunk(
        doc_id="playbook",
        source_file="q4_retention_policy_playbook.pdf",
        chunk_index=1,
        text="International roaming bill shock offers a 50 percent courtesy rerate.",
        page_start=3,
        page_end=3,
        section_path=("3. Operational Policies",),
        has_table=False,
    )

    written = index_chunks([c1, c2], embedder=embedder, store=store)
    assert written == 2
    assert store.count() == 2

    # Re-indexing identical chunks is idempotent (no duplicate rows)
    index_chunks([c1, c2], embedder=embedder, store=store)
    assert store.count() == 2

    # Filter checks
    assert matches_filters(c1, SearchFilters(has_table=True)) is True
    assert matches_filters(c2, SearchFilters(has_table=True)) is False
    assert (
        store.count(SearchFilters(source_files=("billing_escalation_sop.md",))) == 1
    )
    assert store.count(SearchFilters(section_prefix="reason code")) == 1
    assert store.count(SearchFilters(min_page=2, max_page=3)) == 1

    # Dense search ranks the matching topic first
    query_vec = embedder.embed_texts(["RC-TRADE-VAL warehouse dispute REV-LOG-ADJ"])[0]
    dense_hits = store.dense_search(query_vec, top_k=2)
    assert dense_hits[0][0].chunk_id == c1.chunk_id

    # Lexical search ranks exact identifier hit first
    lex_hits = store.lexical_search("RC-TRADE-VAL", top_k=2)
    assert len(lex_hits) == 1
    assert lex_hits[0][0].chunk_id == c1.chunk_id

    store.clear()
    assert store.count() == 0


def test_build_sql_where_clause_is_strictly_parameterized() -> None:
    empty_sql, empty_params = build_sql_where_clause(None)
    assert empty_sql == "TRUE"
    assert empty_params == []

    malicious_prefix = "'; DROP TABLE document_chunks; --"
    filters = SearchFilters(
        source_files=("billing_escalation_sop.md",),
        doc_ids=("sop",),
        has_table=True,
        section_prefix=malicious_prefix,
        min_page=1,
        max_page=2,
    )
    where_sql, params = build_sql_where_clause(filters)

    # User input must NEVER appear in the SQL template string
    assert "DROP TABLE" not in where_sql
    assert "billing_escalation_sop.md" not in where_sql
    assert where_sql.count("%s") == 6
    assert params == [
        ["billing_escalation_sop.md"],
        ["sop"],
        True,
        f"%{malicious_prefix}%",
        1,
        2,
    ]


@pytest.mark.integration
def test_postgres_chunk_store_roundtrip() -> None:
    db_url = os.getenv("RAG_DATABASE_URL")
    if not db_url:
        pytest.skip(
            "Set RAG_DATABASE_URL to run PostgreSQL + pgvector integration test."
        )

    embedder = LocalLexicalEmbedder(dimensions=768)
    c1 = _make_chunk(
        doc_id="sop_pg_test",
        source_file="billing_escalation_sop.md",
        chunk_index=0,
        text=(
            "Reason code RC-TRADE-VAL requires photo audit "
            "and REV-LOG-ADJ up to $400."
        ),
        section_path=("2. CRM Reason Code Mapping",),
        has_table=True,
    )
    c2 = _make_chunk(
        doc_id="playbook_pg_test",
        source_file="q4_retention_policy_playbook.pdf",
        chunk_index=1,
        text=(
            "Macro-tower outage exceeding 4 hours qualifies "
            "for 2-day prorated credit."
        ),
        page_start=3,
        page_end=3,
        section_path=("3. Network Outages",),
        has_table=False,
    )

    with PostgresChunkStore(db_url) as store:
        store.initialize_schema()
        store.clear()
        try:
            index_chunks([c1, c2], embedder=embedder, store=store)
            assert store.count() == 2
            assert store.count(SearchFilters(has_table=True)) == 1

            query_vec = embedder.embed_texts(["RC-TRADE-VAL photo audit"])[0]
            dense_hits = store.dense_search(query_vec, top_k=2)
            assert dense_hits[0][0].chunk_id == c1.chunk_id

            lex_hits = store.lexical_search("RC-TRADE-VAL", top_k=2)
            assert lex_hits[0][0].chunk_id == c1.chunk_id
        finally:
            store.clear()
