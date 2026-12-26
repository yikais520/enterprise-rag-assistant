"""Offline unit tests for Week 11 BoundedEnterpriseAgent control loops & fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
from enterprise_rag_assistant.cli import agent_main
from enterprise_rag_assistant.corpus_generator import generate_all_corpus_files
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.guardrails import Role
from enterprise_rag_assistant.llm import (
    ConversationMessage,
    LlmTurnOutput,
    OfflineRuleAgentLLM,
)
from enterprise_rag_assistant.models import (
    AgentStopReason,
    RetrievalMethod,
    ToolCallRequest,
    ToolDefinition,
)
from enterprise_rag_assistant.rerankers import LexicalCrossEncoderReranker
from enterprise_rag_assistant.retrieval_eval import build_retrieval_suite, ingest_corpus
from enterprise_rag_assistant.retrievers import Retriever
from enterprise_rag_assistant.sql_engine import SQLiteWarehouseExecutor
from enterprise_rag_assistant.store import InMemoryChunkStore


class _ScriptedLLM:
    """Deterministic test double returning pre-scripted LlmTurnOutputs."""

    model_name = "scripted-test-llm"

    def __init__(self, turns: Sequence[LlmTurnOutput | Exception]) -> None:
        self._turns = list(turns)
        self.seen_messages: list[list[ConversationMessage]] = []

    def generate_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
    ) -> LlmTurnOutput:
        _ = (system_prompt, tools)
        self.seen_messages.append(list(messages))
        if not self._turns:
            return LlmTurnOutput(text="Done.")
        item = self._turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _build_offline_retriever(tmp_path: Path) -> Retriever:
    pdf_path, md_path = generate_all_corpus_files(tmp_path)
    embedder = LocalLexicalEmbedder(dimensions=256)
    reranker = LexicalCrossEncoderReranker()
    store = InMemoryChunkStore()
    ingest_corpus(pdf_path, md_path, embedder=embedder, store=store)
    return build_retrieval_suite(store, embedder=embedder, reranker=reranker)[
        RetrievalMethod.HYBRID_RERANK
    ]


def test_offline_agent_combines_policy_rag_and_read_only_sql(tmp_path: Path) -> None:
    retriever = _build_offline_retriever(tmp_path)
    warehouse = SQLiteWarehouseExecutor()
    try:
        agent = BoundedEnterpriseAgent(
            role=Role.ANALYST,
            llm=OfflineRuleAgentLLM(),
            retriever=retriever,
            warehouse=warehouse,
        )
        resp = agent.run(
            "Which Platinum accounts in the West region are HIGH churn risk "
            "and what retention credit rules apply?"
        )
        assert resp.stop_reason == AgentStopReason.COMPLETED
        assert resp.fallback_used is False
        assert resp.iterations == 3
        assert resp.tool_calls_count == 3
        assert all(ms > 0 for ms in resp.stage_ms.values())
        assert sum(resp.stage_ms.values()) == pytest.approx(resp.total_latency_ms)
        assert (
            resp.stage_ms["tools"]
            >= sum(
                result.latency_ms for step in resp.trace for result in step.tool_results
            )
            - 0.002
        )  # Each nested tool timer rounds to the nearest microsecond.
        assert len(resp.citations) >= 1
        assert len(resp.sql_queries_executed) == 1
        assert "ACCT-1001" in resp.answer
        assert "ACCT-1002" in resp.answer
    finally:
        warehouse.close()


def test_agent_blocks_unsafe_sql_and_allows_model_self_correction(
    tmp_path: Path,
) -> None:
    retriever = _build_offline_retriever(tmp_path)
    warehouse = SQLiteWarehouseExecutor()
    scripted = _ScriptedLLM(
        [
            # Turn 1: model tries a forbidden DELETE + unknown tool
            LlmTurnOutput(
                tool_calls=(
                    ToolCallRequest(
                        call_id="c1",
                        tool_name="query_warehouse_sql",
                        arguments={"sql": "DELETE FROM scored_accounts"},
                    ),
                    ToolCallRequest(
                        call_id="c2",
                        tool_name="nonexistent_tool",
                        arguments={},
                    ),
                )
            ),
            # Turn 2: model repairs SQL using a valid read-only SELECT
            LlmTurnOutput(
                tool_calls=(
                    ToolCallRequest(
                        call_id="c3",
                        tool_name="query_warehouse_sql",
                        arguments={
                            "sql": (
                                "SELECT COUNT(*) AS cnt FROM dead_letter_records "
                                "WHERE status = 'pending'"
                            )
                        },
                    ),
                )
            ),
            # Turn 3: final answer
            LlmTurnOutput(text="There are 2 pending dead-letter records."),
        ]
    )
    try:
        agent = BoundedEnterpriseAgent(
            role=Role.ANALYST,
            llm=scripted,
            retriever=retriever,
            warehouse=warehouse,
        )
        resp = agent.run("How many pending dead letters exist?")

        assert resp.stop_reason == AgentStopReason.COMPLETED
        assert resp.fallback_used is False
        assert resp.answer == "There are 2 pending dead-letter records."
        # Turn 1 tool results both recorded structured errors safely
        assert resp.trace[0].tool_results[0].ok is False
        assert "SQL safety violation" in (resp.trace[0].tool_results[0].error or "")
        assert resp.trace[0].tool_results[1].ok is False
        assert "Unknown tool" in (resp.trace[0].tool_results[1].error or "")
        # Only the valid SELECT was executed
        assert len(resp.sql_queries_executed) == 1
    finally:
        warehouse.close()


def test_agent_enforces_max_iterations_loop_guard_and_llm_error_fallback(
    tmp_path: Path,
) -> None:
    retriever = _build_offline_retriever(tmp_path)
    warehouse = SQLiteWarehouseExecutor()
    try:
        # 1. Duplicate tool-call loop detection
        loop_llm = _ScriptedLLM(
            [
                LlmTurnOutput(
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c1",
                            tool_name="list_warehouse_schema",
                            arguments={},
                        ),
                    )
                ),
                LlmTurnOutput(
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c2",
                            tool_name="list_warehouse_schema",
                            arguments={},
                        ),
                    )
                ),
            ]
        )
        loop_resp = BoundedEnterpriseAgent(
            role=Role.ANALYST, llm=loop_llm, retriever=retriever, warehouse=warehouse
        ).run("List schema")
        assert loop_resp.stop_reason == AgentStopReason.LOOP_DETECTED_FALLBACK
        assert loop_resp.fallback_used is True

        # 2. Max iterations cap
        endless_llm = _ScriptedLLM(
            [
                LlmTurnOutput(
                    tool_calls=(
                        ToolCallRequest(
                            call_id=f"c{i}",
                            tool_name="search_policy_docs",
                            arguments={"query": f"retention rule {i}", "top_k": 1},
                        ),
                    )
                )
                for i in range(5)
            ]
        )
        cap_resp = BoundedEnterpriseAgent(
            llm=endless_llm,
            retriever=retriever,
            warehouse=warehouse,
            max_iterations=2,
        ).run("What are the retention rules?")
        assert cap_resp.stop_reason == AgentStopReason.MAX_ITERATIONS_REACHED
        assert cap_resp.fallback_used is True
        assert cap_resp.iterations == 2
        assert len(cap_resp.citations) >= 1

        # 3. LLM error -> deterministic retrieval-only fallback with citations
        failing_llm = _ScriptedLLM([RuntimeError("Simulated 503 outage")])
        err_resp = BoundedEnterpriseAgent(
            llm=failing_llm, retriever=retriever, warehouse=warehouse
        ).run("What is the manager audit rule for RC-TRADE-VAL?")
        assert err_resp.stop_reason == AgentStopReason.LLM_ERROR_FALLBACK
        assert err_resp.fallback_used is True
        assert err_resp.stage_ms["model"] > 0
        assert err_resp.stage_ms["tools"] > 0
        assert len(err_resp.citations) >= 1
        assert "billing_escalation_sop.md" in err_resp.citations[0]
    finally:
        warehouse.close()


def test_cli_rag_agent_offline_exit_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_ROLE", "analyst")
    code = agent_main(
        [
            "Which West Platinum accounts are high churn risk?",
            "--raw-dir",
            str(tmp_path),
            "--show-trace",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Stop: completed" in out
    assert "ACCT-1001" in out
    assert "Read-Only SQL Executed:" in out
    assert "Agent Execution Trace:" in out
