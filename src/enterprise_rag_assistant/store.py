"""Chunk storage abstraction: In-Memory (offline/CI) & PostgreSQL + pgvector.

Why put both backends behind one `ChunkStore` protocol?
1. Fast, zero-infra unit tests & GitHub Actions CI run deterministically against
   `InMemoryChunkStore`.
2. Local Docker (`docker-compose.yml`) and cloud Neon Postgres run the exact same
   retrieval & agent pipeline against `PostgresChunkStore` with HNSW vector search,
   GIN full-text indexes, and idempotent upserts.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from importlib.resources import files
from typing import Any, Protocol

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from enterprise_rag_assistant.embeddings import Embedder, cosine_similarity
from enterprise_rag_assistant.guardrails import redact
from enterprise_rag_assistant.models import (
    ChunkingStrategy,
    ChunkMetadata,
    DocumentChunk,
    ElementType,
    IndexedChunk,
    SearchFilters,
)

logger = logging.getLogger(__name__)

_SIMPLE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


class ChunkStore(Protocol):
    """Common storage & search interface for in-memory and Postgres stores."""

    def upsert_chunks(self, chunks: Sequence[IndexedChunk]) -> int:
        """Insert or update indexed chunks idempotently; return count written."""
        ...

    def list_chunks(self, filters: SearchFilters | None = None) -> list[IndexedChunk]:
        """Return all stored chunks matching optional metadata pre-filters."""
        ...

    def dense_search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return top-k chunks ordered by descending cosine similarity."""
        ...

    def lexical_search(
        self,
        query_text: str,
        *,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Return top-k chunks ordered by descending lexical relevance score."""
        ...

    def count(self, filters: SearchFilters | None = None) -> int:
        """Return number of stored chunks matching optional metadata pre-filters."""
        ...

    def clear(self) -> None:
        """Remove all chunks from the store."""
        ...


def matches_filters(chunk: DocumentChunk, filters: SearchFilters | None) -> bool:
    """Evaluate structured SearchFilters identically to Postgres WHERE predicates."""
    if filters is None:
        return True

    meta = chunk.metadata
    if filters.source_files and meta.source_file not in filters.source_files:
        return False
    if filters.doc_ids and meta.doc_id not in filters.doc_ids:
        return False
    if filters.has_table is not None and meta.has_table != filters.has_table:
        return False
    if filters.section_prefix is not None:
        breadcrumb = " > ".join(meta.section_path).lower()
        if filters.section_prefix.lower() not in breadcrumb:
            return False
    if filters.min_page is not None and meta.page_end < filters.min_page:
        return False
    if filters.max_page is not None and meta.page_start > filters.max_page:
        return False
    return True


def build_sql_where_clause(
    filters: SearchFilters | None,
) -> tuple[str, list[Any]]:
    """Build a strictly parameterized SQL WHERE clause for `document_chunks`.

    All filter values are bound via `%s` placeholders—never interpolated into SQL.
    """
    if filters is None:
        return "TRUE", []

    clauses: list[str] = []
    params: list[Any] = []

    if filters.source_files:
        clauses.append("source_file = ANY(%s)")
        params.append(list(filters.source_files))
    if filters.doc_ids:
        clauses.append("doc_id = ANY(%s)")
        params.append(list(filters.doc_ids))
    if filters.has_table is not None:
        clauses.append("has_table = %s")
        params.append(filters.has_table)
    if filters.section_prefix is not None:
        clauses.append("section_breadcrumb ILIKE %s")
        params.append(f"%{filters.section_prefix}%")
    if filters.min_page is not None:
        clauses.append("page_end >= %s")
        params.append(filters.min_page)
    if filters.max_page is not None:
        clauses.append("page_start <= %s")
        params.append(filters.max_page)

    if not clauses:
        return "TRUE", []
    return " AND ".join(clauses), params


def index_chunks(
    chunks: Sequence[DocumentChunk],
    *,
    embedder: Embedder,
    store: ChunkStore,
) -> int:
    """Embed DocumentChunks in one batched call and upsert them into any ChunkStore."""
    if not chunks:
        return 0

    vectors = embedder.embed_texts([redact(chunk.text) for chunk in chunks])
    indexed = [
        IndexedChunk(
            chunk=chunk,
            embedding=tuple(vec),
            embedding_model=embedder.model_name,
        )
        for chunk, vec in zip(chunks, vectors, strict=True)
    ]
    written = store.upsert_chunks(indexed)
    logger.info(
        "Indexed %d chunks using embedder=%s into %s",
        written,
        embedder.model_name,
        type(store).__name__,
    )
    return written


class InMemoryChunkStore:
    """Deterministic zero-dependency ChunkStore for local experiments and CI tests."""

    def __init__(self) -> None:
        self._records: dict[str, IndexedChunk] = {}

    def upsert_chunks(self, chunks: Sequence[IndexedChunk]) -> int:
        for item in chunks:
            self._records[item.chunk.chunk_id] = item
        return len(chunks)

    def list_chunks(self, filters: SearchFilters | None = None) -> list[IndexedChunk]:
        return [
            item
            for item in self._records.values()
            if matches_filters(item.chunk, filters)
        ]

    def dense_search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        scored: list[tuple[DocumentChunk, float]] = []
        for item in self.list_chunks(filters):
            sim = cosine_similarity(query_embedding, item.embedding)
            scored.append((item.chunk, sim))
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return scored[:top_k]

    def lexical_search(
        self,
        query_text: str,
        *,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Simple normalized term-overlap fallback (full BM25 is in retrievers.py)."""
        query_tokens = set(_SIMPLE_TOKEN_RE.findall(query_text.lower()))
        if not query_tokens:
            return []
        scored: list[tuple[DocumentChunk, float]] = []
        for item in self.list_chunks(filters):
            chunk_tokens = set(_SIMPLE_TOKEN_RE.findall(item.chunk.text.lower()))
            overlap = len(query_tokens & chunk_tokens)
            if overlap > 0:
                score = overlap / len(query_tokens)
                scored.append((item.chunk, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return scored[:top_k]

    def count(self, filters: SearchFilters | None = None) -> int:
        return len(self.list_chunks(filters))

    def clear(self) -> None:
        self._records.clear()


def _load_init_sql() -> str:
    return (
        files("enterprise_rag_assistant")
        .joinpath("sql", "001_init_rag_chunks.sql")
        .read_text(encoding="utf-8")
    )


def _row_to_document_chunk(row: dict[str, Any]) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=str(row["chunk_id"]),
        text=str(row["text"]),
        metadata=ChunkMetadata(
            doc_id=str(row["doc_id"]),
            source_file=str(row["source_file"]),
            doc_title=str(row["doc_title"]),
            strategy=ChunkingStrategy(str(row["strategy"])),
            chunk_index=int(row["chunk_index"]),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            section_path=tuple(row["section_path"] or ()),
            element_types=tuple(ElementType(et) for et in (row["element_types"] or ())),
            has_table=bool(row["has_table"]),
            token_estimate=int(row["token_estimate"]),
            char_count=int(row["char_count"]),
            content_hash=str(row["content_hash"]),
        ),
    )


def _row_to_indexed_chunk(row: dict[str, Any]) -> IndexedChunk:
    raw_vec = row["embedding"]
    if isinstance(raw_vec, Vector):
        embedding = tuple(float(v) for v in raw_vec.to_list())
    else:
        embedding = tuple(float(v) for v in raw_vec)
    return IndexedChunk(
        chunk=_row_to_document_chunk(row),
        embedding=embedding,
        embedding_model=str(row["embedding_model"]),
    )


class PostgresChunkStore:
    """PostgreSQL + pgvector ChunkStore with HNSW dense + GIN tsvector lexical search.

    Uses `psycopg_pool.ConnectionPool` and registers `pgvector` codecs automatically
    on every connection. Use as a context manager or call `.close()` on shutdown.
    """

    def __init__(
        self,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 5,
    ) -> None:
        self._pool: ConnectionPool[Any] = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            configure=self._configure_connection,
            kwargs={"row_factory": dict_row},
            open=True,
        )

    @staticmethod
    def _configure_connection(conn: Connection[Any]) -> None:
        conn.autocommit = True
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.autocommit = False
        register_vector(conn)

    def __enter__(self) -> PostgresChunkStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Drain and close all pooled database connections."""
        self._pool.close()

    def initialize_schema(self) -> None:
        """Apply idempotent DDL (`001_init_rag_chunks.sql`) on startup."""
        ddl = _load_init_sql()
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()
        logger.info("Initialized PostgreSQL + pgvector schema for document_chunks")

    def upsert_chunks(self, chunks: Sequence[IndexedChunk]) -> int:
        if not chunks:
            return 0

        sql = """
            INSERT INTO document_chunks (
                chunk_id, doc_id, source_file, doc_title, strategy, chunk_index,
                page_start, page_end, section_path, section_breadcrumb,
                element_types, has_table, token_estimate, char_count,
                content_hash, text, embedding_model, embedding, updated_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s, %s, NOW()
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                source_file = EXCLUDED.source_file,
                doc_title = EXCLUDED.doc_title,
                strategy = EXCLUDED.strategy,
                chunk_index = EXCLUDED.chunk_index,
                page_start = EXCLUDED.page_start,
                page_end = EXCLUDED.page_end,
                section_path = EXCLUDED.section_path,
                section_breadcrumb = EXCLUDED.section_breadcrumb,
                element_types = EXCLUDED.element_types,
                has_table = EXCLUDED.has_table,
                token_estimate = EXCLUDED.token_estimate,
                char_count = EXCLUDED.char_count,
                content_hash = EXCLUDED.content_hash,
                text = EXCLUDED.text,
                embedding_model = EXCLUDED.embedding_model,
                embedding = EXCLUDED.embedding,
                updated_at = NOW()
        """

        rows = [
            (
                item.chunk.chunk_id,
                item.chunk.metadata.doc_id,
                item.chunk.metadata.source_file,
                item.chunk.metadata.doc_title,
                item.chunk.metadata.strategy.value,
                item.chunk.metadata.chunk_index,
                item.chunk.metadata.page_start,
                item.chunk.metadata.page_end,
                list(item.chunk.metadata.section_path),
                " > ".join(item.chunk.metadata.section_path),
                [et.value for et in item.chunk.metadata.element_types],
                item.chunk.metadata.has_table,
                item.chunk.metadata.token_estimate,
                item.chunk.metadata.char_count,
                item.chunk.metadata.content_hash,
                item.chunk.text,
                item.embedding_model,
                Vector(list(item.embedding)),
            )
            for item in chunks
        ]

        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, rows)
            conn.commit()
        return len(rows)

    def list_chunks(self, filters: SearchFilters | None = None) -> list[IndexedChunk]:
        where_sql, params = build_sql_where_clause(filters)
        sql = f"""
            SELECT chunk_id, doc_id, source_file, doc_title, strategy, chunk_index,
                   page_start, page_end, section_path, element_types, has_table,
                   token_estimate, char_count, content_hash, text,
                   embedding_model, embedding
            FROM document_chunks
            WHERE {where_sql}
            ORDER BY source_file ASC, chunk_index ASC
        """
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [_row_to_indexed_chunk(row) for row in rows]

    def dense_search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        where_sql, filter_params = build_sql_where_clause(filters)
        vec = Vector(list(query_embedding))
        sql = f"""
            SELECT chunk_id, doc_id, source_file, doc_title, strategy, chunk_index,
                   page_start, page_end, section_path, element_types, has_table,
                   token_estimate, char_count, content_hash, text,
                   1.0 - (embedding <=> %s) AS similarity
            FROM document_chunks
            WHERE {where_sql}
            ORDER BY embedding <=> %s ASC, chunk_id ASC
            LIMIT %s
        """
        params: list[Any] = [vec, *filter_params, vec, top_k]
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [(_row_to_document_chunk(row), float(row["similarity"])) for row in rows]

    def lexical_search(
        self,
        query_text: str,
        *,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Full-text search combining English stemming + simple exact-code matching."""
        where_sql, filter_params = build_sql_where_clause(filters)
        sql = f"""
            WITH q AS (
                SELECT
                    websearch_to_tsquery('english', %s) AS eng_q,
                    websearch_to_tsquery('simple', %s) AS exact_q
            )
            SELECT c.chunk_id, c.doc_id, c.source_file, c.doc_title, c.strategy,
                   c.chunk_index, c.page_start, c.page_end, c.section_path,
                   c.element_types, c.has_table, c.token_estimate, c.char_count,
                   c.content_hash, c.text,
                   (
                       ts_rank_cd(c.search_tsv, q.eng_q)
                       + 1.5 * ts_rank_cd(c.exact_tsv, q.exact_q)
                   ) AS lexical_score
            FROM document_chunks AS c
            CROSS JOIN q
            WHERE ({where_sql})
              AND (c.search_tsv @@ q.eng_q OR c.exact_tsv @@ q.exact_q)
            ORDER BY lexical_score DESC, c.chunk_id ASC
            LIMIT %s
        """
        params: list[Any] = [query_text, query_text, *filter_params, top_k]
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [
            (_row_to_document_chunk(row), float(row["lexical_score"])) for row in rows
        ]

    def count(self, filters: SearchFilters | None = None) -> int:
        where_sql, params = build_sql_where_clause(filters)
        sql = f"SELECT COUNT(*) AS cnt FROM document_chunks WHERE {where_sql}"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
        return int(row["cnt"]) if row is not None else 0

    def clear(self) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE document_chunks")
            conn.commit()
