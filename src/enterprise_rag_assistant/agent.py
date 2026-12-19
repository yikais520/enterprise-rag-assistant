"""Week 11: Bounded structured tool-calling agent with deterministic fallback paths.

Control-loop engineering guarantees:
1. Strict JSON-schema tool contracts validated via Pydantic v2 before execution.
2. Hard caps on `max_iterations` and `max_tool_calls` (zero runaway token spend).
3. Duplicate tool-call loop detection (stops stuck models deterministically).
4. Structured error feedback on bad arguments or blocked SQL so the model can
   self-correct cleanly inside its budget.
5. Deterministic fallbacks on LLM errors, budget exhaustion, or stuck loops:
   always returns an auditable `AgentResponse` with citations & SQL trace.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from enterprise_rag_assistant.llm import (
    ConversationMessage,
    LlmTurnOutput,
    ToolCallingLLM,
)
from enterprise_rag_assistant.models import (
    AgentResponse,
    AgentStepTrace,
    AgentStopReason,
    RetrievalMethod,
    SearchFilters,
    SearchQuery,
    ToolCallRequest,
    ToolDefinition,
    ToolExecutionResult,
)
from enterprise_rag_assistant.retrievers import Retriever
from enterprise_rag_assistant.sql_engine import SqlSafetyError, WarehouseExecutor

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """You are a grounded Enterprise Telecom Operations & \
Retention Assistant.

Rules you MUST follow:
1. Never invent policy numbers, promo codes, approval levels, or subscriber account \
metrics. Always call tools to verify facts before answering.
2. Use `search_policy_docs` to look up Q4 Retention Policy Playbook rules, bill credit \
caps, disqualifying exceptions (90-day lookback, EIP >45 days past due, holiday \
West/South Director override), and Billing Escalation SOP SLAs/reason codes.
3. For any question about subscriber accounts, churn runs, revenue at risk, or dead \
letters, call `list_warehouse_schema` first, then run a safe read-only SELECT query \
using `query_warehouse_sql`. Always filter `scored_accounts` to the latest batch \
(`run_id = (SELECT MAX(run_id) FROM churn_runs)`) unless asked about historical trends.
4. Cross-check warehouse account eligibility fields (`tenure_months`, \
`last_credit_days_ago`, `eip_days_past_due`, `region`, `churn_probability`) against \
the retrieved policy exceptions before recommending a credit or promo code.
5. Cite exact document citations `[file, p. X, Section]` returned by \
`search_policy_docs` in your final answer, and keep responses crisp and executive-ready.
6. Be economical with tool calls: once you have retrieved the policy rules and the \
warehouse rows needed to answer the question, synthesize your final answer immediately \
without running redundant follow-up queries.
"""


class SearchPolicyDocsInput(BaseModel):
    """Strict input schema for hybrid RAG policy retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        description="Natural-language or exact-code query to search policy docs.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Number of top reranked policy chunks to return (1-10).",
    )
    source_file: str | None = Field(
        default=None,
        description=(
            "Optional exact filename filter: 'q4_retention_policy_playbook.pdf' "
            "or 'billing_escalation_sop.md'."
        ),
    )
    has_table: bool | None = Field(
        default=None,
        description="Optional filter: true to return only table-bearing chunks.",
    )
    section_prefix: str | None = Field(
        default=None,
        description="Optional case-insensitive section heading substring filter.",
    )


class ListWarehouseSchemaInput(BaseModel):
    """Strict empty input schema for warehouse catalog inspection."""

    model_config = ConfigDict(extra="forbid")


class QueryWarehouseSqlInput(BaseModel):
    """Strict input schema for read-only analytical SQL execution."""

    model_config = ConfigDict(extra="forbid")

    sql: str = Field(
        ...,
        min_length=1,
        description=(
            "Single read-only PostgreSQL SELECT query against allowlisted tables "
            "(churn_runs, scored_accounts, dead_letter_records)."
        ),
    )


class _RegisteredTool:
    """Internal binding of ToolDefinition, input schema model, and handler."""

    def __init__(
        self,
        *,
        definition: ToolDefinition,
        input_model: type[BaseModel],
        handler: Callable[[Any], dict[str, Any]],
    ) -> None:
        self.definition = definition
        self.input_model = input_model
        self.handler = handler


class EnterpriseToolRegistry:
    """Typed registry of validated tools exposed to the Week 11 agent."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        warehouse: WarehouseExecutor,
        candidate_k: int = 15,
    ) -> None:
        self._retriever = retriever
        self._warehouse = warehouse
        self._candidate_k = candidate_k
        self._tools: dict[str, _RegisteredTool] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        self._tools["search_policy_docs"] = _RegisteredTool(
            definition=ToolDefinition(
                name="search_policy_docs",
                description=(
                    "Search the Q4 Retention Policy Playbook and Billing Escalation "
                    "SOP using two-stage hybrid retrieval + cross-encoder reranking. "
                    "Returns ranked text snippets with exact source citations."
                ),
                parameters_schema=SearchPolicyDocsInput.model_json_schema(),
            ),
            input_model=SearchPolicyDocsInput,
            handler=self._run_search_policy_docs,
        )
        self._tools["list_warehouse_schema"] = _RegisteredTool(
            definition=ToolDefinition(
                name="list_warehouse_schema",
                description=(
                    "Inspect allowlisted telecom warehouse tables, column names, "
                    "types, and business meanings before writing SQL."
                ),
                parameters_schema=ListWarehouseSchemaInput.model_json_schema(),
            ),
            input_model=ListWarehouseSchemaInput,
            handler=self._run_list_warehouse_schema,
        )
        self._tools["query_warehouse_sql"] = _RegisteredTool(
            definition=ToolDefinition(
                name="query_warehouse_sql",
                description=(
                    "Execute a single read-only PostgreSQL SELECT query against "
                    "allowlisted analytical tables (churn_runs, scored_accounts, "
                    "dead_letter_records). Writes, DDL, and system tables are blocked."
                ),
                parameters_schema=QueryWarehouseSqlInput.model_json_schema(),
            ),
            input_model=QueryWarehouseSqlInput,
            handler=self._run_query_warehouse_sql,
        )

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(item.definition for item in self._tools.values())

    def _run_search_policy_docs(self, args: SearchPolicyDocsInput) -> dict[str, Any]:
        filters = SearchFilters(
            source_files=(args.source_file,) if args.source_file else (),
            has_table=args.has_table,
            section_prefix=args.section_prefix,
        )
        search_query = SearchQuery(
            text=args.query,
            top_k=args.top_k,
            candidate_k=max(self._candidate_k, args.top_k),
            method=self._retriever.method,
            filters=filters,
        )
        resp = self._retriever.retrieve(search_query)
        return {
            "method": resp.method.value,
            "result_count": len(resp.results),
            "results": [
                {
                    "rank": hit.rank,
                    "score": hit.score,
                    "citation": hit.citation,
                    "text": hit.chunk.text,
                }
                for hit in resp.results
            ],
        }

    def _run_list_warehouse_schema(
        self, args: ListWarehouseSchemaInput
    ) -> dict[str, Any]:
        _ = args
        return self._warehouse.describe_schema()

    def _run_query_warehouse_sql(
        self, args: QueryWarehouseSqlInput
    ) -> dict[str, Any]:
        result = self._warehouse.execute_read_only(args.sql)
        return {
            "executed_sql": result.executed_sql,
            "columns": list(result.columns),
            "row_count": result.row_count,
            "truncated": result.truncated,
            "rows": list(result.rows),
        }

    def execute(self, call: ToolCallRequest) -> ToolExecutionResult:
        """Validate arguments and execute one tool call safely without raising."""
        started = time.perf_counter()
        registered = self._tools.get(call.tool_name)
        if registered is None:
            valid_names = ", ".join(sorted(self._tools))
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                ok=False,
                error=(
                    f"Unknown tool '{call.tool_name}'. Available tools: {valid_names}"
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )

        try:
            validated_args = registered.input_model.model_validate(call.arguments)
            output = registered.handler(validated_args)
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                ok=True,
                output=output,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        except ValidationError as exc:
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                ok=False,
                error=f"Invalid tool arguments: {exc.errors()}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        except SqlSafetyError as exc:
            logger.warning("SQL guardrail blocked query: %s", exc)
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                ok=False,
                error=f"SQL safety violation: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        except Exception as exc:
            logger.warning("Tool '%s' failed: %s", call.tool_name, exc)
            return ToolExecutionResult(
                call_id=call.call_id,
                tool_name=call.tool_name,
                ok=False,
                error=f"Tool execution error: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )


def _call_signature(call: ToolCallRequest) -> str:
    canonical_args = json.dumps(call.arguments, sort_keys=True, default=str)
    return f"{call.tool_name}:{canonical_args}"


def _build_deterministic_fallback_answer(
    *,
    question: str,
    stop_reason: AgentStopReason,
    citations: Sequence[str],
    sql_results: Sequence[ToolExecutionResult],
    policy_snippets: Sequence[tuple[str, str]],
    error_detail: str | None = None,
) -> str:
    """Construct a safe, auditable answer whenever the agent terminates early."""
    lines = [
        f"Deterministic fallback triggered ({stop_reason.value}) for: {question}",
    ]
    if error_detail:
        lines.append(f"- Cause: {error_detail}")

    if sql_results:
        lines.append("- Verified warehouse SQL observations collected before stop:")
        for res in sql_results:
            rows = res.output.get("rows", [])
            lines.append(
                f"  - Query `{res.output.get('executed_sql', '')}` "
                f"returned {len(rows)} row(s)."
            )
            for row in rows[:3]:
                summary = ", ".join(f"{k}={v}" for k, v in row.items())
                lines.append(f"    - {summary}")

    if policy_snippets:
        lines.append("- Grounded policy citations retrieved:")
        for citation, snippet in policy_snippets[:3]:
            preview = " ".join(snippet.split())[:180]
            lines.append(f"  - {citation}: {preview}...")
    elif citations:
        lines.append("- Citations gathered: " + ", ".join(citations))
    else:
        lines.append(
            "- No verified tool evidence was gathered; escalate to an analyst."
        )

    return "\n".join(lines)


class BoundedEnterpriseAgent:
    """Bounded multi-turn tool-calling agent with hard caps and fallbacks."""

    def __init__(
        self,
        *,
        llm: ToolCallingLLM,
        retriever: Retriever,
        warehouse: WarehouseExecutor,
        max_iterations: int = 5,
        max_tool_calls: int = 8,
        candidate_k: int = 15,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1.")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1.")
        self._llm = llm
        self._retriever = retriever
        self._registry = EnterpriseToolRegistry(
            retriever=retriever,
            warehouse=warehouse,
            candidate_k=candidate_k,
        )
        self._max_iterations = max_iterations
        self._max_tool_calls = max_tool_calls
        self._system_prompt = system_prompt

    def run(self, question: str) -> AgentResponse:
        """Execute the bounded control loop and return a grounded AgentResponse."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be blank.")

        started = time.perf_counter()
        messages: list[ConversationMessage] = [
            ConversationMessage(role="user", content=cleaned_question)
        ]
        traces: list[AgentStepTrace] = []
        citations: list[str] = []
        policy_snippets: list[tuple[str, str]] = []
        sql_queries: list[str] = []
        sql_ok_results: list[ToolExecutionResult] = []
        seen_signatures: set[str] = set()
        tool_calls_count = 0

        for iteration in range(1, self._max_iterations + 1):
            try:
                turn: LlmTurnOutput = self._llm.generate_turn(
                    system_prompt=self._system_prompt,
                    messages=messages,
                    tools=self._registry.definitions,
                )
            except Exception as exc:
                logger.warning(
                    "LLM turn %d failed; invoking RAG fallback: %s",
                    iteration,
                    exc,
                )
                # Deterministic retrieval-only fallback when the LLM provider fails
                if not policy_snippets:
                    self._populate_fallback_retrieval(
                        cleaned_question, citations, policy_snippets
                    )
                fallback_answer = _build_deterministic_fallback_answer(
                    question=cleaned_question,
                    stop_reason=AgentStopReason.LLM_ERROR_FALLBACK,
                    citations=citations,
                    sql_results=sql_ok_results,
                    policy_snippets=policy_snippets,
                    error_detail=str(exc),
                )
                return AgentResponse(
                    question=cleaned_question,
                    answer=fallback_answer,
                    stop_reason=AgentStopReason.LLM_ERROR_FALLBACK,
                    fallback_used=True,
                    iterations=iteration - 1,
                    tool_calls_count=tool_calls_count,
                    citations=tuple(citations),
                    sql_queries_executed=tuple(sql_queries),
                    trace=tuple(traces),
                    model_name=self._llm.model_name,
                    total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )

            # No tool calls -> final answer produced cleanly!
            if not turn.tool_calls:
                final_text = (turn.text or "").strip()
                if not final_text:
                    final_text = _build_deterministic_fallback_answer(
                        question=cleaned_question,
                        stop_reason=AgentStopReason.COMPLETED,
                        citations=citations,
                        sql_results=sql_ok_results,
                        policy_snippets=policy_snippets,
                    )
                traces.append(
                    AgentStepTrace(
                        iteration=iteration,
                        assistant_message=final_text,
                    )
                )
                return AgentResponse(
                    question=cleaned_question,
                    answer=final_text,
                    stop_reason=AgentStopReason.COMPLETED,
                    fallback_used=False,
                    iterations=iteration,
                    tool_calls_count=tool_calls_count,
                    citations=tuple(citations),
                    sql_queries_executed=tuple(sql_queries),
                    trace=tuple(traces),
                    model_name=self._llm.model_name,
                    total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )

            # Check duplicate-call loop & tool-call budget BEFORE executing
            requested_sigs = [_call_signature(c) for c in turn.tool_calls]
            if any(sig in seen_signatures for sig in requested_sigs):
                fallback_answer = _build_deterministic_fallback_answer(
                    question=cleaned_question,
                    stop_reason=AgentStopReason.LOOP_DETECTED_FALLBACK,
                    citations=citations,
                    sql_results=sql_ok_results,
                    policy_snippets=policy_snippets,
                    error_detail="Repeated identical tool call detected; stopped loop.",
                )
                traces.append(
                    AgentStepTrace(
                        iteration=iteration,
                        thought=turn.text,
                        tool_calls=turn.tool_calls,
                        assistant_message=fallback_answer,
                    )
                )
                return AgentResponse(
                    question=cleaned_question,
                    answer=fallback_answer,
                    stop_reason=AgentStopReason.LOOP_DETECTED_FALLBACK,
                    fallback_used=True,
                    iterations=iteration,
                    tool_calls_count=tool_calls_count,
                    citations=tuple(citations),
                    sql_queries_executed=tuple(sql_queries),
                    trace=tuple(traces),
                    model_name=self._llm.model_name,
                    total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )

            if tool_calls_count + len(turn.tool_calls) > self._max_tool_calls:
                fallback_answer = _build_deterministic_fallback_answer(
                    question=cleaned_question,
                    stop_reason=AgentStopReason.MAX_TOOL_CALLS_REACHED,
                    citations=citations,
                    sql_results=sql_ok_results,
                    policy_snippets=policy_snippets,
                    error_detail=(
                        f"Exceeded max_tool_calls budget ({self._max_tool_calls})."
                    ),
                )
                traces.append(
                    AgentStepTrace(
                        iteration=iteration,
                        thought=turn.text,
                        tool_calls=turn.tool_calls,
                        assistant_message=fallback_answer,
                    )
                )
                return AgentResponse(
                    question=cleaned_question,
                    answer=fallback_answer,
                    stop_reason=AgentStopReason.MAX_TOOL_CALLS_REACHED,
                    fallback_used=True,
                    iterations=iteration,
                    tool_calls_count=tool_calls_count,
                    citations=tuple(citations),
                    sql_queries_executed=tuple(sql_queries),
                    trace=tuple(traces),
                    model_name=self._llm.model_name,
                    total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )

            # Execute requested tool calls and record full audit trace
            results: list[ToolExecutionResult] = []
            for call, sig in zip(turn.tool_calls, requested_sigs, strict=True):
                seen_signatures.add(sig)
                res = self._registry.execute(call)
                tool_calls_count += 1
                results.append(res)
                self._collect_evidence(
                    res, citations, policy_snippets, sql_queries, sql_ok_results
                )

            messages.append(
                ConversationMessage(
                    role="assistant",
                    content=turn.text,
                    tool_calls=turn.tool_calls,
                )
            )
            messages.append(
                ConversationMessage(
                    role="tool",
                    tool_results=tuple(results),
                )
            )
            traces.append(
                AgentStepTrace(
                    iteration=iteration,
                    thought=turn.text,
                    tool_calls=turn.tool_calls,
                    tool_results=tuple(results),
                )
            )

        # Exhausted max_iterations without a final assistant text turn
        if not policy_snippets and not sql_ok_results:
            self._populate_fallback_retrieval(
                cleaned_question, citations, policy_snippets
            )
        fallback_answer = _build_deterministic_fallback_answer(
            question=cleaned_question,
            stop_reason=AgentStopReason.MAX_ITERATIONS_REACHED,
            citations=citations,
            sql_results=sql_ok_results,
            policy_snippets=policy_snippets,
            error_detail=(
                f"Reached max_iterations cap ({self._max_iterations}) "
                "without final synthesis."
            ),
        )
        return AgentResponse(
            question=cleaned_question,
            answer=fallback_answer,
            stop_reason=AgentStopReason.MAX_ITERATIONS_REACHED,
            fallback_used=True,
            iterations=self._max_iterations,
            tool_calls_count=tool_calls_count,
            citations=tuple(citations),
            sql_queries_executed=tuple(sql_queries),
            trace=tuple(traces),
            model_name=self._llm.model_name,
            total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def _collect_evidence(
        self,
        res: ToolExecutionResult,
        citations: list[str],
        policy_snippets: list[tuple[str, str]],
        sql_queries: list[str],
        sql_ok_results: list[ToolExecutionResult],
    ) -> None:
        if not res.ok:
            return
        if res.tool_name == "search_policy_docs":
            for item in res.output.get("results", []):
                citation = str(item.get("citation", "")).strip()
                text = str(item.get("text", "")).strip()
                if citation and citation not in citations:
                    citations.append(citation)
                if citation and text:
                    policy_snippets.append((citation, text))
        elif res.tool_name == "query_warehouse_sql":
            executed_sql = str(res.output.get("executed_sql", "")).strip()
            if executed_sql:
                sql_queries.append(executed_sql)
            sql_ok_results.append(res)

    def _populate_fallback_retrieval(
        self,
        question: str,
        citations: list[str],
        policy_snippets: list[tuple[str, str]],
    ) -> None:
        try:
            resp = self._retriever.retrieve(
                SearchQuery(
                    text=question,
                    top_k=3,
                    candidate_k=15,
                    method=RetrievalMethod(self._retriever.method),
                )
            )
            for hit in resp.results:
                if hit.citation not in citations:
                    citations.append(hit.citation)
                policy_snippets.append((hit.citation, hit.chunk.text))
        except Exception as exc:
            logger.warning("Fallback retrieval also failed: %s", exc)
