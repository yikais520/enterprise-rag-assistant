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

## Empirical Benchmark Results (`rag-benchmark --live-gemini --show-transitions`)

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

### Key Trade-offs Learned Empirically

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

## Quickstart

```bash
# Install dependencies
uv sync

# Run offline benchmark (zero API keys required)
uv run rag-benchmark --show-transitions

# Optional: run with live Google Gemini Embeddings (free tier)
# Set RAG_GEMINI_API_KEY in a local .env file (gitignored), then run:
uv run rag-benchmark --live-gemini --show-transitions

# Quality checks (mirrors GitHub Actions CI)
uv run ruff check src tests
uv run mypy src
uv run pytest -v
```

---

## Roadmap
- [x] **Week 9:** Document parsing (naive vs. layout-aware), chunking trade-offs (recursive, layout-aware, semantic), citation contracts, benchmark CLI, tests & CI.
- [ ] **Week 10:** Hybrid retrieval (BM25 + dense `pgvector`) and cross-encoder reranking.
- [ ] **Week 11:** Structured tool calling and bounded read-only SQL agent.
- [ ] **Week 12:** Custom Model Context Protocol (MCP) server.
