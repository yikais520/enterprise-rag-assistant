# Enterprise RAG Assistant

Grounded enterprise document and data assistant (**Repo 2** — Months 3–4 of the AI Engineer / Forward Deployed Engineer roadmap). Sits downstream of [api-ingestion-service](../api-ingestion-service) to combine messy corporate policy PDFs/Markdown with live warehouse subscriber metrics—returning **cited, auditable answers**.

---

## Week 9 Architecture: Document Parsing & Chunking Trade-offs

```mermaid
flowchart LR
    subgraph RawDocs["Messy Enterprise Corpus (data/raw/)"]
        PDF["q4_retention_policy_playbook.pdf\n(3 pp, running headers/footers,\ncross-page 18-row table, callout,\nfootnotes, unheaded topic shifts)"]
        MD["billing_escalation_sop.md\n(nested headings, SLA & reason\ncode tables, blockquote warnings)"]
    end

    subgraph Parsers["DocumentParser Protocol (parsers.py)"]
        Naive["NaivePdfParser\n(pypdf baseline)"]
        LayoutPDF["LayoutAwarePdfParser\n(pdfplumber: margin crop,\ntable bbox exclusion,\ntypography + section stack)"]
        MDParser["MarkdownStructureParser\n(headings, atomic tables,\ncallouts, lists)"]
    end

    subgraph Contracts["Typed Pydantic v2 Contracts (models.py)"]
        PD["ParsedDocument\n-> tuple[ParsedElement, ...]"]
        DC["list[DocumentChunk]\n(section_path, page range,\nhas_table, SHA-256 content_hash)"]
    end

    subgraph Chunkers["Chunker Protocol (chunkers.py)"]
        Rec["RecursiveChunker\n(char separators + overlap)"]
        Lay["LayoutAwareChunker\n(section breadcrumbs,\nheader-repeating table splits,\nfootnote pairing)"]
        Sem["SemanticChunker\n(local-valley cosine drops\nvia Embedder protocol)"]
    end

    subgraph Embedders["Embedder Protocol (embeddings.py)"]
        Gem["GeminiEmbedder\n(gemini-embedding-001, 768 dims,\nx-goog-api-key header, tenacity)"]
        Lex["LocalLexicalEmbedder\n(offline deterministic CI fallback)"]
    end

    PDF --> Naive --> PD
    PDF --> LayoutPDF --> PD
    MD --> MDParser --> PD
    PD --> Rec --> DC
    PD --> Lay --> DC
    PD --> Sem --> DC
    Gem -.-> Sem
    Lex -.-> Sem
```

---

## Week 9 Empirical Benchmark Results (`rag-benchmark --live-gemini --show-transitions`)

Measured directly on our generated 3-page telecom PDF and Markdown SOP using **`gemini-embedding-001`** (`outputDimensionality=768`, L2-normalized):

| Document | Pipeline | Chunks | Tokens (min/avg/max) | Section Citations | Table Chunks | Intact Tables | Header/Footer Leaks | Chopped Starts |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `q4_retention_policy_playbook.pdf` | `naive_pdf + recursive` | 14 | 69 / 179.4 / 203 | 0.0% | 3 | 0.0% | 3 | 7 |
| `q4_retention_policy_playbook.pdf` | `layout_pdf + recursive` | 17 | 97 / 151.2 / 203 | 0.0% | 3 | 33.3% | 0 | 12 |
| `q4_retention_policy_playbook.pdf` | `layout_pdf + layout_aware` | 19 | 38 / 131.7 / 252 | 94.7% | 3 | 100.0% | 0 | 0 |
| `q4_retention_policy_playbook.pdf` | `layout_pdf + semantic` | 14 | 38 / 170.4 / 400 | 92.9% | 2 | 100.0% | 0 | 0 |
| `billing_escalation_sop.md` | `markdown + recursive` | 9 | 51 / 146.7 / 206 | 0.0% | 2 | 0.0% | 0 | 4 |
| `billing_escalation_sop.md` | `markdown + layout_aware` | 10 | 51 / 139.0 / 204 | 100.0% | 3 | 100.0% | 0 | 0 |
| `billing_escalation_sop.md` | `markdown + semantic` | 8 | 51 / 163.6 / 304 | 100.0% | 2 | 100.0% | 0 | 0 |

### Key Parsing & Chunking Trade-offs Learned Empirically

1. **Parsing before chunking matters most:** `NaivePdfParser` (`pypdf`) leaked running headers & footers into 3 chunks and flattened the 18-row Q4 Bill Credit Matrix (`0%` intact tables). Cropping page margins and excluding table bounding boxes in `LayoutAwarePdfParser` (`pdfplumber`) eliminated boilerplate leaks and preserved structured Markdown tables across the Page 1 → Page 2 break.
2. **Good parsing + naive chunking still breaks tables:** Running `RecursiveChunker` even on a *cleanly parsed* PDF sliced mid-table (only `33.3%` intact tables), dropped column headers from orphaned Silver/Bronze/SMB rows, and created 12 mid-word chopped starts (`d |`, `ve |`, `g account...`) from blind character overlap.
3. **`LayoutAwareChunker` is the production default for structured enterprise docs:** `$0` embedding API cost during chunking, `100%` intact tables (repeating `| Tier | ...` column headers whenever a table splits), adjacent `*Footnote` pairing onto table chunks, and contextual `Section: Parent > Child` breadcrumb injection for exact `[file, p. X, Section]` citations.
4. **Why `SemanticChunker` needed `local_valley` detection:** On PDF Page 3 (4 unheaded operational topics), `gemini-embedding-001` similarities sat in a narrow domain cone (`0.777`–`0.875`). A global percentile threshold got tricked by varying subtopic cohesion (`0.827` shift vs. `0.809` same-topic), whereas **local-valley trough detection** caught **3/3 real topic shifts with 0 false splits**:
   - `sim=0.875` — Macro-tower outage → Mass outage batch *(kept together)*
   - `sim=0.827` — Mass outage batch → Warehouse trade-in disputes **`<-- SPLIT`**
   - `sim=0.875` — Warehouse trade-in → IMEI warranty swap *(kept together)*
   - `sim=0.777` — IMEI warranty swap → Number Transfer PIN **`<-- SPLIT`**
   - `sim=0.809` — Number Transfer PIN → Multi-line family port-out *(kept together)*
   - `sim=0.802` — Multi-line family port-out → International roaming **`<-- SPLIT`**

---

## Week 10 Architecture: Hybrid Retrieval & Cross-Encoder Reranking

```mermaid
flowchart LR
    Q["SearchQuery\n(text, top_k=3, candidate_k=15,\nSearchFilters)"]

    subgraph Store["ChunkStore Protocol (store.py)"]
        Mem["InMemoryChunkStore\n(deterministic offline/CI)"]
        PG["PostgresChunkStore\n(pgvector HNSW cosine +\nEnglish & exact GIN tsvector)"]
    end

    subgraph Stage1["Stage 1: High-Recall Retrieval (retrievers.py)"]
        BM25["BM25Retriever\n(compound-code tokenizer:\nRC-TRADE-VAL, SOC-5G-UNL)"]
        Dense["DenseRetriever\n(gemini-embedding-001,\n768-dim cosine)"]
        RRF["HybridRRFRetriever\n(Reciprocal Rank Fusion,\nk=60 -> top 15 candidates)"]
    end

    subgraph Stage2["Stage 2: Cross-Encoder Reranking (rerankers.py)"]
        CE["LocalCrossEncoderReranker\n(fastembed ONNX CPU:\nXenova/ms-marco-MiniLM-L-6-v2)"]
        Out["RetrievalResponse\n(top_k RetrievedChunks +\nexact citations + StageScores)"]
    end

    Q --> BM25
    Q --> Dense
    Store -.-> BM25
    Store -.-> Dense
    BM25 --> RRF
    Dense --> RRF
    RRF --> CE --> Out
```

---

## Week 10 Empirical Retrieval Eval (`rag-eval --live-gemini --live-reranker --show-diagnostics`)

Evaluated **before touching any LLM generation prompts** across **16 fact-anchored telecom queries** (4 slices × 4 queries) over 29 layout-aware chunks (`top_k=3`, `candidate_k=15`, `gemini-embedding-001` + local CPU ONNX `Xenova/ms-marco-MiniLM-L-6-v2`):

### Overall Retrieval Metrics

| Retrieval Method | Hit@3 | Recall@3 | Precision@3 | MRR | NDCG@3 | Avg Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 87.5% | 87.5% | 29.2% | 0.875 | 0.875 | 1.26 |
| `dense` | 93.8% | 93.8% | 31.2% | 0.729 | 0.783 | 193.41 |
| `hybrid_rrf` | 93.8% | 93.8% | 31.2% | 0.740 | 0.791 | 194.68 |
| `hybrid_rerank` | **100.0%** | **100.0%** | **33.3%** | **0.969** | **0.977** | 417.04 |

*(Note: With 1 ground-truth chunk per query and `k=3`, the theoretical maximum `Precision@3` is `33.3%`.)*

### Breakdown by Query Category (`MRR` and `Hit@3`)

| Query Category | Queries | `bm25` MRR (Hit@3) | `dense` MRR (Hit@3) | `hybrid_rrf` MRR (Hit@3) | `hybrid_rerank` MRR (Hit@3) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `exact_code` | 4 | 1.000 (100%) | 0.667 (100%) | 0.750 (100%) | **1.000 (100%)** |
| `semantic` | 4 | 0.750 (75%) | 0.875 (100%) | 0.833 (100%) | **1.000 (100%)** |
| `table_lookup` | 4 | 1.000 (100%) | 0.625 (100%) | 0.625 (100%) | 0.875 (100%) |
| `policy_exception` | 4 | 0.750 (75%) | 0.750 (75%) | 0.750 (75%) | **1.000 (100%)** |

### Key Retrieval Trade-offs Learned Empirically

1. **BM25 is unbeatable on exact telecom SKUs, but blind to paraphrases:** Custom compound-code tokenization (`RC-TRADE-VAL`, `SOC-5G-UNL`, `RET-GOLD-110`, `/v1/dead-letters`) gave BM25 `1.000` MRR on both `exact_code` and `table_lookup` in `1.26 ms`, but it missed `sem-02` (*"porting code"* vs. *"Number Transfer PIN"*) and `exc-01` (*"two months ago"* vs. *"90 calendar days"*).
2. **Dense embeddings close vocabulary gaps, but lose sharp identifier precision:** `gemini-embedding-001` lifted `semantic` `Hit@3` from `75%` → `100%` (catching `sem-02` at `#2`), yet ranked exact-code queries `RC-TRADE-VAL` and `SOC-5G-UNL` down at `#3` (`exact_code` MRR `0.667`).
3. **Hybrid RRF alone is a Stage-1 *recall* engine, not a final ranker:** Merging BM25 + Dense via RRF (`k=60`) preserved high recall (`candidate_k=15` captured all 16 ground-truth chunks, including `exc-01`), but equal-weight rank fusion slightly diluted BM25's `#1` exact-code hits down to `#2`.
4. **Stage-2 Cross-Encoder Reranking delivers the best of both worlds at `$0` API cost:** Jointly scoring `(query, chunk)` pairs with local ONNX `Xenova/ms-marco-MiniLM-L-6-v2` pushed `Hit@3` to **`100.0%`**, `MRR` to **`0.969`** (15/16 queries ranked `#1`), and `NDCG@3` to **`0.977`**—rescuing `exc-01` from a Stage-1 top-3 `miss` straight to **`#1`** while restoring `code-01` and `code-02` to **`#1`**.

---

## Quickstart

```bash
# Install dependencies
uv sync

# Week 9: Parsing & chunking benchmark (offline, zero API keys required)
uv run rag-benchmark --show-transitions

# Week 10: Retrieval evaluation harness (offline deterministic CI mode)
uv run rag-eval --show-diagnostics

# Week 10: Ad-hoc cited retrieval query with stage-score diagnostics
uv run rag-search "RC-TRADE-VAL manager audit rule" --source-file billing_escalation_sop.md

# Optional: Run live with Gemini Embeddings + local ONNX cross-encoder reranker
# (Set RAG_GEMINI_API_KEY in a local gitignored .env file)
uv run rag-eval --live-gemini --live-reranker --show-diagnostics

# Optional: Run against local PostgreSQL + pgvector (port 5433)
docker compose up -d
RAG_DATABASE_URL="postgresql://rag:localragpassword@127.0.0.1:5433/rag_db" \
  uv run pytest -m integration -v
RAG_DATABASE_URL="postgresql://rag:localragpassword@127.0.0.1:5433/rag_db" \
  uv run rag-eval --pgvector --live-gemini --live-reranker --show-diagnostics

# Quality checks (mirrors GitHub Actions CI)
uv run ruff check src tests
uv run mypy src
uv run pytest -v
```

---

## Roadmap
- [x] **Week 9:** Document parsing (naive vs. layout-aware), chunking trade-offs (recursive, layout-aware, semantic), citation contracts, benchmark CLI, tests & CI.
- [x] **Week 10:** Hybrid retrieval (BM25 + dense `pgvector` HNSW/GIN), local ONNX cross-encoder reranking, pre-prompt retrieval evaluation harness (`Hit@k`, `Recall@k`, `Precision@k`, `MRR`, `NDCG@k`), and `rag-eval` / `rag-search` CLIs.
- [ ] **Week 11:** Structured tool calling and bounded read-only SQL agent.
- [ ] **Week 12:** Custom Model Context Protocol (MCP) server.
