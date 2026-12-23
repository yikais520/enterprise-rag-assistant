"""Week 12: Custom Model Context Protocol (MCP) Server for Enterprise RAG & SQL.

Exposes the Repo 2 retrieval, read-only SQL warehouse, and bounded agent pipelines
over the official MCP 2.x JSON-RPC protocol (`stdio` and `streamable-http`):

- **Tools (all strictly read-only & annotated):**
  1. `search_policy_docs` — Two-stage Hybrid RRF + ONNX Cross-Encoder policy search
     returning exact `[file, p. X, Section]` citations and per-stage score traces.
  2. `list_warehouse_schema` — Allowlisted Repo 1 warehouse catalog (`churn_runs`,
     `scored_accounts`, `dead_letter_records`).
  3. `query_warehouse_sql` — `sqlglot` AST-validated, read-only SQL execution with
     auto-`LIMIT` clamping and DB-level read-only locks.
  4. `ask_enterprise_assistant` — End-to-end bounded tool-calling agent combining
     policy RAG and analytical SQL with citations & SQL audit log.
- **Resources (read-only JSON URIs):**
  - `enterprise://warehouse/schema`
  - `enterprise://warehouse/latest-churn-summary`
  - `enterprise://corpus/manifest`
- **Prompts (parameterized operational templates):**
  - `triage_high_churn_region`
  - `investigate_dead_letters`

Important stdio discipline: NEVER write logs or diagnostics to `stdout` when running
in `stdio` mode, because `stdout` carries raw MCP JSON-RPC 2.0 frames.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from enterprise_rag_assistant.agent import (
    BoundedEnterpriseAgent,
    EnterpriseToolRegistry,
)
from enterprise_rag_assistant.guardrails import Role, clean_payload
from enterprise_rag_assistant.llm import OfflineRuleAgentLLM
from enterprise_rag_assistant.models import (
    AgentStopReason,
    DocumentChunk,
    ToolCallRequest,
)
from enterprise_rag_assistant.retrievers import Retriever
from enterprise_rag_assistant.sql_engine import WarehouseExecutor

SERVER_NAME = "enterprise-rag-assistant"
SERVER_VERSION = "0.1.0"
SERVER_INSTRUCTIONS = (
    "Grounded Enterprise Telecom Operations & Retention MCP Server. "
    "Use `search_policy_docs` for Q4 Retention Policy Playbook rules and Billing "
    "Escalation SOP procedures (always cite exact `[file, p. X, Section]` citations). "
    "Use `list_warehouse_schema` before calling `query_warehouse_sql` to inspect "
    "allowlisted analytical tables (`churn_runs`, `scored_accounts`, "
    "`dead_letter_records`). All SQL execution is strictly read-only."
)

_READ_ONLY_TOOL_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def build_mcp_client_config(
    *,
    project_dir: Path,
    live_gemini: bool = False,
    live_reranker: bool = False,
    postgres: bool = False,
) -> dict[str, Any]:
    """Generate a ready-to-paste `mcpServers` JSON config for MCP clients."""
    args: list[str] = [
        "--directory",
        str(project_dir.resolve()),
        "run",
        "rag-mcp",
    ]
    if live_gemini:
        args.append("--live-gemini")
    if live_reranker:
        args.append("--live-reranker")
    if postgres:
        args.append("--postgres")

    return {
        "mcpServers": {
            SERVER_NAME: {
                "command": "uv",
                "args": args,
            }
        }
    }


def _build_corpus_manifest(
    chunks: Sequence[DocumentChunk],
    *,
    embedder_name: str,
    reranker_name: str,
    store_backend: str,
    warehouse_backend: str,
) -> dict[str, Any]:
    doc_counts: Counter[str] = Counter()
    table_counts: Counter[str] = Counter()
    max_pages: dict[str, int] = {}

    for chunk in chunks:
        src = chunk.metadata.source_file
        doc_counts[src] += 1
        if chunk.metadata.has_table:
            table_counts[src] += 1
        max_pages[src] = max(max_pages.get(src, 0), chunk.metadata.page_end)

    documents = [
        {
            "source_file": src,
            "chunk_count": count,
            "table_chunk_count": table_counts.get(src, 0),
            "page_count": max_pages.get(src, 0),
        }
        for src, count in sorted(doc_counts.items())
    ]
    return {
        "server": SERVER_NAME,
        "version": SERVER_VERSION,
        "total_chunks": len(chunks),
        "documents": documents,
        "backends": {
            "embedder": embedder_name,
            "reranker": reranker_name,
            "chunk_store": store_backend,
            "warehouse": warehouse_backend,
        },
    }


def build_mcp_server(
    *,
    retriever: Retriever,
    warehouse: WarehouseExecutor,
    agent: BoundedEnterpriseAgent | None = None,
    corpus_chunks: Sequence[DocumentChunk] = (),
    embedder_name: str = "local-lexical-hash-768",
    reranker_name: str = "local-lexical-reranker-v1",
    store_backend: str = "InMemoryChunkStore",
    candidate_k: int = 15,
    role: Role = Role.BILLING,
) -> MCPServer:
    """Construct and wire the Week 12 MCP server with tools, resources, and prompts."""
    role = Role(role)
    if agent is not None and agent.role != role:
        raise ValueError("MCP server and agent roles must match.")
    registry = EnterpriseToolRegistry(
        retriever=retriever,
        warehouse=warehouse,
        candidate_k=candidate_k,
        role=role,
    )

    def invoke(name: str, **kwargs: Any) -> dict[str, Any]:
        result = registry.execute(
            ToolCallRequest(call_id="mcp", tool_name=name, arguments=kwargs)
        )
        if not result.ok:
            return {"ok": False, "error": result.error}
        return {"ok": True, **result.output}

    active_agent = agent or BoundedEnterpriseAgent(
        llm=OfflineRuleAgentLLM(),
        retriever=retriever,
        warehouse=warehouse,
        candidate_k=candidate_k,
        role=role,
    )

    server = MCPServer(
        name=SERVER_NAME,
        title="Enterprise RAG & Read-Only SQL Assistant",
        description=(
            "Grounded hybrid RAG policy search + AST-validated read-only telecom "
            "warehouse SQL server with source citations on every answer."
        ),
        instructions=SERVER_INSTRUCTIONS,
        version=SERVER_VERSION,
        log_level="WARNING",
    )

    # ------------------------------------------------------------------
    # MCP TOOLS (4 strictly read-only, typed, auditable enterprise tools)
    # ------------------------------------------------------------------

    @server.tool(
        name="search_policy_docs",
        title="Search Enterprise Policy Documents",
        description=(
            "Search the Q4 Retention Policy Playbook (PDF) and Billing Escalation "
            "SOP (Markdown) via two-stage Hybrid RRF + Cross-Encoder Reranking. "
            "Returns ranked chunks with exact `[file, p. X, Section]` citations "
            "and per-stage BM25/Dense/RRF/Rerank scores."
        ),
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
    )
    def search_policy_docs(
        query: str,
        top_k: int = 3,
        source_file: str | None = None,
        has_table: bool | None = None,
        section_prefix: str | None = None,
    ) -> dict[str, Any]:
        result = invoke(
            "search_policy_docs",
            query=query,
            top_k=top_k,
            source_file=source_file,
            has_table=has_table,
            section_prefix=section_prefix,
        )
        result.setdefault("results", [])
        return result

    @server.tool(
        name="list_warehouse_schema",
        title="List Allowlisted Warehouse Schema",
        description=(
            "Return allowlisted telecom warehouse tables (`churn_runs`, "
            "`scored_accounts`, `dead_letter_records`), column types, and "
            "eligibility column semantics before running SQL queries."
        ),
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
    )
    def list_warehouse_schema() -> dict[str, Any]:
        result = invoke("list_warehouse_schema")
        if not result["ok"]:
            return result
        result.pop("ok")
        return {"ok": True, "schema": result}

    @server.tool(
        name="query_warehouse_sql",
        title="Execute Safe Read-Only Warehouse SQL",
        description=(
            "Validate and execute a single read-only PostgreSQL SELECT query against "
            "allowlisted analytical tables (`churn_runs`, `scored_accounts`, "
            "`dead_letter_records`). Enforces `sqlglot` AST read-only validation, "
            "table allowlists, auto-LIMIT clamping, and DB read-only locks."
        ),
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
    )
    def query_warehouse_sql(sql: str) -> dict[str, Any]:
        result = invoke("query_warehouse_sql", sql=sql)
        result.setdefault("rows", [])
        return result

    @server.tool(
        name="ask_enterprise_assistant",
        title="Ask Grounded Enterprise RAG + SQL Assistant",
        description=(
            "Run the bounded multi-turn tool-calling agent combining policy RAG "
            "and read-only warehouse SQL to answer cross-source operational "
            "questions with source citations and an auditable SQL trace."
        ),
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
    )
    def ask_enterprise_assistant(question: str) -> dict[str, Any]:
        cleaned = question.strip()
        if not cleaned:
            return {"ok": False, "error": "Question cannot be blank."}
        response = active_agent.run(cleaned)
        return {
            "ok": response.stop_reason != AgentStopReason.BLOCKED,
            "question": response.question,
            "answer": response.answer,
            "stop_reason": response.stop_reason.value,
            "fallback_used": response.fallback_used,
            "iterations": response.iterations,
            "tool_calls_count": response.tool_calls_count,
            "citations": list(response.citations),
            "sql_queries_executed": list(response.sql_queries_executed),
            "model_name": response.model_name,
            "total_latency_ms": response.total_latency_ms,
        }

    # ------------------------------------------------------------------
    # MCP RESOURCES (3 read-only JSON enterprise context URIs)
    # ------------------------------------------------------------------

    @server.resource(
        "enterprise://warehouse/schema",
        name="warehouse_schema",
        title="Allowlisted Telecom Warehouse Schema",
        description="JSON catalog of allowlisted warehouse tables & column semantics.",
        mime_type="application/json",
    )
    def warehouse_schema_resource() -> str:
        result = invoke("list_warehouse_schema")
        if result["ok"]:
            result.pop("ok")
        return json.dumps(result, indent=2)

    @server.resource(
        "enterprise://warehouse/latest-churn-summary",
        name="latest_churn_summary",
        title="Latest Nightly Churn Run Summary",
        description=(
            "Live read-only snapshot of the latest `churn_runs` batch, regional "
            "HIGH-risk rollup, and pending `dead_letter_records` count."
        ),
        mime_type="application/json",
    )
    def latest_churn_summary_resource() -> str:
        if role != Role.ANALYST:
            role.audit("churn_summary", "deny", "role")
            return json.dumps({"ok": False, "error": "Access denied."})
        try:
            payload = clean_payload(churn_summary())
        except Exception:
            role.audit("churn_summary", "error")
            return json.dumps({"ok": False, "error": "Summary unavailable."})
        role.audit("churn_summary", "allow")
        return json.dumps(payload, indent=2, default=str)

    def churn_summary() -> dict[str, Any]:
        latest_run = warehouse.execute_read_only(
            "SELECT run_id, source, generated_at, total_processed, flagged_count, "
            "dead_letter_count, total_annual_rev_at_risk "
            "FROM churn_runs ORDER BY run_id DESC LIMIT 1"
        )
        by_region = warehouse.execute_read_only(
            "SELECT region, COUNT(*) AS high_risk_accounts, "
            "SUM(annual_rev_at_risk) AS annual_rev_at_risk "
            "FROM scored_accounts "
            "WHERE run_id = (SELECT MAX(run_id) FROM churn_runs) "
            "AND risk_tier = 'HIGH' "
            "GROUP BY region ORDER BY annual_rev_at_risk DESC"
        )
        pending_dlq = warehouse.execute_read_only(
            "SELECT COUNT(*) AS pending_dead_letters "
            "FROM dead_letter_records WHERE status = 'pending'"
        )
        regional_rows = [
            {
                **row,
                "annual_rev_at_risk": round(float(row["annual_rev_at_risk"]), 2),
            }
            for row in by_region.rows
        ]
        return {
            "latest_run": latest_run.rows[0] if latest_run.rows else None,
            "high_risk_by_region": regional_rows,
            "pending_dead_letters": (
                int(pending_dlq.rows[0]["pending_dead_letters"])
                if pending_dlq.rows
                else 0
            ),
        }

    @server.resource(
        "enterprise://corpus/manifest",
        name="corpus_manifest",
        title="Indexed Enterprise Policy Corpus Manifest",
        description="Document counts, chunk counts, and active retrieval backends.",
        mime_type="application/json",
    )
    def corpus_manifest_resource() -> str:
        manifest = _build_corpus_manifest(
            [c for c in corpus_chunks if c.metadata.source_file in role.sources],
            embedder_name=embedder_name,
            reranker_name=reranker_name,
            store_backend=store_backend,
            warehouse_backend=warehouse.backend_name,
        )
        role.audit("manifest", "allow")
        return json.dumps(clean_payload(manifest), indent=2)

    # ------------------------------------------------------------------
    # MCP PROMPTS (2 reusable operational triage workflows)
    # ------------------------------------------------------------------

    @server.prompt(
        name="triage_high_churn_region",
        title="Triage High-Churn Subscribers by Region & Tier",
        description=(
            "Cross-check live high-risk subscriber accounts against Q4 retention "
            "bill credit caps, 90-day lookback, EIP arrears, and holiday overrides."
        ),
    )
    def triage_high_churn_region(
        region: str = "West",
        plan_tier: str = "Platinum",
    ) -> str:
        if (
            role != Role.ANALYST
            or region not in {"West", "East", "North", "South"}
            or plan_tier
            not in {"Platinum", "Gold", "Silver", "Bronze", "Prepaid", "SMB-Flex"}
        ):
            role.audit("triage_prompt", "deny")
            return "Access denied or invalid prompt parameters."
        role.audit("triage_prompt", "allow")
        return (
            f"Perform a Q4 retention triage for `{plan_tier}` subscribers in the "
            f"`{region}` region from the latest nightly churn run:\n"
            "1. Call `list_warehouse_schema` to confirm column names.\n"
            "2. Call `query_warehouse_sql` on `scored_accounts` filtered to "
            "`run_id = (SELECT MAX(run_id) FROM churn_runs)`, "
            f"`region = '{region}'`, `plan_tier = '{plan_tier}'`, and "
            "`risk_tier = 'HIGH'`.\n"
            "3. Call `search_policy_docs` to retrieve the Q4 Master Bill Credit "
            "Matrix, Section 1.2 Disqualifying Policy Exceptions (90-day lookback, "
            "EIP >45 days past due), and Section 1.3 Regional Promo Freeze Overrides.\n"
            "4. Produce an account-by-account decision table listing eligibility, "
            "max credit, promo code, approval level, and exact `[file, p. X, Section]` "
            "citations for every policy rule applied."
        )

    @server.prompt(
        name="investigate_dead_letters",
        title="Investigate Quarantined Dead-Letter Records",
        description=(
            "Audit quarantined subscriber ingestion records and pair them with the "
            "Billing Escalation SOP remediation runbook."
        ),
    )
    def investigate_dead_letters(status: str = "pending") -> str:
        if role != Role.ANALYST or status not in {"pending", "replayed", "discarded"}:
            role.audit("dead_letters_prompt", "deny")
            return "Access denied or invalid prompt parameters."
        role.audit("dead_letters_prompt", "allow")
        return (
            f"Investigate `{status}` dead-letter ingestion records:\n"
            "1. Call `query_warehouse_sql` on `dead_letter_records` where "
            f"`status = '{status}'` ordered by `occurred_at DESC`.\n"
            "2. Call `search_policy_docs` for `dead_letter_records`, "
            "`/v1/dead-letters`, and `X-Request-ID` remediation guidance in "
            "`billing_escalation_sop.md`.\n"
            "3. Summarize affected request IDs, root-cause parse errors, and the "
            "exact SOP recovery steps with citations."
        )

    return server
