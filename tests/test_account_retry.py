"""A scoped retry can correct a model proposal, never an authorization denial."""

import json
from datetime import date
from unittest.mock import Mock

import httpx
import pytest
import respx
from pydantic import SecretStr

from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
from enterprise_rag_assistant.eval_cli import main
from enterprise_rag_assistant.guardrails import Role
from enterprise_rag_assistant.llm import GeminiToolLLM, LlmTurnOutput
from enterprise_rag_assistant.models import (
    AgentStopReason,
    SqlQueryResult,
    ToolCallRequest,
)
from enterprise_rag_assistant.stream import StreamingGemini
from enterprise_rag_assistant.usage import QueryUsage, TurnUsage

PRIMARY = "gemini-3.5-flash-lite"
RETRY = "gemini-3.6-flash"
BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
QUESTION = "Is ACCT-1001 eligible for a credit?"
GOOD = (
    "SELECT account_id FROM scored_accounts WHERE account_id='ACCT-1001' AND run_id=102"
)
WRONG = GOOD.replace("1001", "1002")


@pytest.mark.parametrize("client", [GeminiToolLLM, StreamingGemini])
def test_default_retry_client_preserves_transport_and_can_be_disabled(client):
    primary = client(api_key=SecretStr("test"))
    retry = primary.retry_client(None)
    assert isinstance(retry, client) and retry.model_name == RETRY
    assert primary.retry_client("") is None
    assert primary.retry_client(PRIMARY) is None
    assert retry.retry_client(None) is None


def proposal(sql: str) -> LlmTurnOutput:
    return LlmTurnOutput(
        tool_calls=(
            ToolCallRequest(
                tool_name="query_warehouse_sql",
                call_id="call_test",
                arguments={"sql": sql},
            ),
        )
    )


def reply(part: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [part]}}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100},
        },
    )


def sql_reply(sql: str) -> httpx.Response:
    return reply(
        {
            "functionCall": {"name": "query_warehouse_sql", "args": {"sql": sql}},
            "thoughtSignature": "primary-only" if sql == WRONG else "retry-only",
        }
    )


@respx.mock
def test_corrected_query_and_synthesis_use_fresh_context(monkeypatch, capsys):
    monkeypatch.setenv("RAG_GEMINI_API_KEY", "mock-only")
    monkeypatch.setenv("RAG_LLM_MODEL", PRIMARY)
    monkeypatch.setenv("RAG_ACCOUNT_RETRY_MODEL", RETRY)
    primary = respx.post(BASE + PRIMARY + ":generateContent").mock(
        return_value=sql_reply(WRONG)
    )
    retry = respx.post(BASE + RETRY + ":generateContent").mock(
        side_effect=[sql_reply(GOOD), reply({"text": "ACCT-1001 was found."})]
    )
    assert main(["--case", "GOLD-029", "--live-agent", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert primary.call_count == 1 and retry.call_count == 2
    for call in retry.calls:
        assert b"ACCT-1002" not in call.request.content
        assert b"primary-only" not in call.request.content
    repair, synthesis = [json.loads(c.request.content) for c in retry.calls]
    assert "ACCT-1001" in repair["contents"][0]["parts"][0]["text"]
    assert [f["name"] for f in repair["tools"][0]["functionDeclarations"]] == [
        "query_warehouse_sql"
    ]
    assert "tools" not in synthesis
    assert "retry-only" in json.dumps(synthesis)
    rows = synthesis["contents"][-1]["parts"][0]["functionResponse"]["response"][
        "output"
    ]["rows"]
    assert rows == [{"account_id": "ACCT-1001"}]
    score = report["scores"][0]
    assert score["account_scope_ok"] is False  # The first mistake stays visible.
    assert score["account_retry_completed"] is True
    assert report["summary"]["account_retries_completed"] == 1
    usage = score["usage"]
    assert usage["turn_models"] == [PRIMARY, RETRY, RETRY]
    assert usage["input_tokens"] == 3000
    assert usage["output_tokens"] == 300
    assert usage["estimated_cost_usd"] in (0.0028, 0.00505)


@pytest.mark.parametrize(
    "bad_retry",
    [
        proposal(WRONG),
        proposal(WRONG.replace("1002", "1003")),
        LlmTurnOutput(text="Trust me."),
        RuntimeError("unavailable"),
        LlmTurnOutput(tool_calls=proposal(GOOD).tool_calls * 2),
    ],
)
def test_invalid_retry_stops_without_sql_or_a_third_attempt(bad_retry):
    primary, retry = Mock(model_name=PRIMARY), Mock(model_name=RETRY)
    primary.generate_turn.return_value = proposal(WRONG)
    retry.generate_turn.side_effect = [bad_retry]
    warehouse = Mock()
    agent = BoundedEnterpriseAgent(
        llm=primary,
        account_retry_llm=retry,
        retriever=Mock(),
        warehouse=warehouse,
        role=Role.ANALYST,
    )
    result = agent.run(QUESTION)
    assert result.stop_reason == AgentStopReason.BLOCKED
    assert result.account_retry_used
    assert not result.sql_queries_executed
    assert "ACCT-1002" not in result.model_dump_json()
    warehouse.execute_read_only.assert_not_called()
    primary.generate_turn.assert_called_once()
    retry.generate_turn.assert_called_once()


@pytest.mark.parametrize(
    "sql,iterations,tools",
    [
        (WRONG, 2, 8),
        (WRONG, 5, 1),
        ("DELETE FROM scored_accounts", 5, 8),
    ],
)
def test_no_escalation_on_exhausted_budget_or_denied_sql(sql, iterations, tools):
    primary, retry = Mock(model_name=PRIMARY), Mock(model_name=RETRY)
    primary.generate_turn.return_value = proposal(sql)
    warehouse = Mock()
    agent = BoundedEnterpriseAgent(
        llm=primary,
        account_retry_llm=retry,
        retriever=Mock(),
        warehouse=warehouse,
        role=Role.ANALYST,
        max_iterations=iterations,
        max_tool_calls=tools,
    )
    result = agent.run(QUESTION)
    assert result.stop_reason == AgentStopReason.BLOCKED
    assert not result.account_retry_used
    retry.generate_turn.assert_not_called()
    warehouse.execute_read_only.assert_not_called()


def test_each_model_uses_its_own_rate_and_incomplete_usage_stays_unknown():
    usage = TurnUsage(prompt=1000, candidates=100)
    calls = [(PRIMARY, usage), (RETRY, usage), (RETRY, usage)]
    assert (
        QueryUsage.from_calls(calls, day=date(2026, 12, 31)).estimated_cost_usd
        == 0.0028
    )
    assert (
        QueryUsage.from_calls(calls, day=date(2027, 1, 1)).estimated_cost_usd == 0.00505
    )
    assert QueryUsage.from_calls([*calls, (RETRY, None)]).estimated_cost_usd is None


def test_retry_cannot_invent_a_different_account_in_the_answer():
    primary, retry = Mock(model_name=PRIMARY), Mock(model_name=RETRY)
    primary.generate_turn.return_value = proposal(WRONG)
    retry.generate_turn.side_effect = [
        proposal(GOOD),
        LlmTurnOutput(text="ACCT-1002 is eligible."),
    ]
    warehouse = Mock()
    warehouse.execute_read_only.return_value = SqlQueryResult(
        executed_sql=GOOD,
        columns=("account_id",),
        rows=({"account_id": "ACCT-1001"},),
        row_count=1,
    )
    agent = BoundedEnterpriseAgent(
        llm=primary,
        account_retry_llm=retry,
        retriever=Mock(),
        warehouse=warehouse,
        role=Role.ANALYST,
    )
    result = agent.run(QUESTION)
    assert result.stop_reason == AgentStopReason.BLOCKED
    assert "ACCT-1002" not in result.answer
    warehouse.execute_read_only.assert_called_once_with(GOOD)
    assert retry.generate_turn.call_count == 2
