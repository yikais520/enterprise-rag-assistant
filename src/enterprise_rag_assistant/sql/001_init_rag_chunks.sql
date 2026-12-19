-- Week 10: PostgreSQL + pgvector document chunk store for hybrid retrieval
-- Idempotent DDL executed during store initialization or manual psql bootstrap.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    doc_title TEXT NOT NULL,
    strategy TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    page_start INTEGER NOT NULL CHECK (page_start >= 1),
    page_end INTEGER NOT NULL CHECK (page_end >= page_start),
    section_path TEXT[] NOT NULL DEFAULT '{}',
    section_breadcrumb TEXT NOT NULL DEFAULT '',
    element_types TEXT[] NOT NULL DEFAULT '{}',
    has_table BOOLEAN NOT NULL DEFAULT FALSE,
    token_estimate INTEGER NOT NULL CHECK (token_estimate >= 1),
    char_count INTEGER NOT NULL CHECK (char_count >= 1),
    content_hash TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    -- Weighted full-text index: section headings weighted 'A', body text weighted 'B'
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_breadcrumb, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(text, '')), 'B')
    ) STORED,
    -- Simple (un-stemmed) index preserves exact promo/reason codes (e.g. RC-TRADE-VAL)
    exact_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('simple', coalesce(section_breadcrumb, '')), 'A') ||
        setweight(to_tsvector('simple', coalesce(text, '')), 'B')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Full-text lexical indexes (English stemmed + simple exact-identifier)
CREATE INDEX IF NOT EXISTS idx_document_chunks_search_tsv
    ON document_chunks USING GIN (search_tsv);

CREATE INDEX IF NOT EXISTS idx_document_chunks_exact_tsv
    ON document_chunks USING GIN (exact_tsv);

-- Relational pre-filtering index for source_file, doc_id, has_table, and page bounds
CREATE INDEX IF NOT EXISTS idx_document_chunks_filters
    ON document_chunks (source_file, doc_id, has_table, page_start, page_end);

-- HNSW cosine distance index for approximate nearest-neighbor dense retrieval
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
