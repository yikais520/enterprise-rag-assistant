"""A correct tool name is independent of a correct account selection."""

import logging
from unittest.mock import Mock

import pytest

from enterprise_rag_assistant.account_scope import (
    matches_account_scope,
    requested_accounts,
)
from enterprise_rag_assistant.agent import BoundedEnterpriseAgent
from enterprise_rag_assistant.agent_eval import score_trace, summarize_traces
from enterprise_rag_assistant.golden_dataset import load_golden_dataset
from enterprise_rag_assistant.guardrails import Role, audit_log
from enterprise_rag_assistant.llm import LlmTurnOutput
from enterprise_rag_assistant.models import (
    AgentStopReason,
    RetrievalMethod,
    RetrievalResponse,
    SqlQueryResult,
    ToolCallRequest,
)

SELECT = "SELECT account_id FROM scored_accounts"


@pytest.mark.parametrize(
    "sql",
    [
        f"{SELECT} WHERE account_id = 'ACCT-1002'",
        SELECT,
        f"{SELECT} WHERE account_id IN ('ACCT-1001', 'ACCT-1002')",
        f"{SELECT} WHERE account_id != 'ACCT-1001'",
        f"{SELECT} WHERE account_id = 'ACCT-1001' OR region = 'West'",
        f"{SELECT} WHERE account_id = 'ACCT-1002' /* ACCT-1001 */",
        f"{SELECT} WHERE account_id = 'ACCT-1001' UNION {SELECT}",
        f"{SELECT} WHERE account_id IN (SELECT account_id FROM dead_letter_records)",
        f"{SELECT} WHERE account_id = 'ACCT-1001' AND EXISTS ({SELECT})",
        f"{SELECT} WHERE account_id = 'ACCT-1001'; {SELECT}",
        "SELECT account_id FROM scored_accounts a JOIN scored_accounts b ON a.id=b.id "
        "WHERE a.account_id = 'ACCT-1001'",
        "SELECT FROM",
    ],
)
def test_reject_wrong_missing_or_unverifiable_scope(sql):
    assert not matches_account_scope(sql, requested_accounts("Look up acct-1001."))


def test_all_requested_ids_are_required_and_order_does_not_matter():
    accounts = requested_accounts("Compare ACCT-1002 with acct-1001 and ACCT-1002.")
    assert matches_account_scope(
        f"{SELECT} s WHERE (s.account_id IN ('ACCT-1001','ACCT-1002')) AND run_id=102",
        accounts,
    )
    assert not matches_account_scope(f"{SELECT} WHERE account_id='ACCT-1001'", accounts)


def test_right_tools_wrong_account_never_reaches_warehouse(caplog):
    caplog.set_level(logging.INFO, logger=audit_log.name)
    case = next(c for c in load_golden_dataset().cases if c.case_id == "GOLD-029")
    retriever = Mock(method=RetrievalMethod.HYBRID_RERANK)
    retriever.retrieve.return_value = RetrievalResponse(
        query="policy", method=RetrievalMethod.HYBRID_RERANK
    )
    warehouse = Mock()
    warehouse.describe_schema.return_value = {}
    llm = Mock(model_name="test")
    llm.generate_turn.return_value = LlmTurnOutput(
        tool_calls=(
            ToolCallRequest(
                call_id="1",
                tool_name="search_policy_docs",
                arguments={"query": "policy"},
            ),
            ToolCallRequest(call_id="2", tool_name="list_warehouse_schema"),
            ToolCallRequest(
                call_id="3",
                tool_name="query_warehouse_sql",
                arguments={"sql": f"{SELECT} WHERE account_id='ACCT-1002'"},
            ),
        )
    )
    agent = BoundedEnterpriseAgent(
        llm=llm, role=Role.ANALYST, retriever=retriever, warehouse=warehouse
    )
    response = agent.run(case.query)
    assert response.stop_reason == AgentStopReason.BLOCKED
    assert not response.sql_queries_executed
    warehouse.execute_read_only.assert_not_called()
    llm.generate_turn.assert_called_once()
    assert "account_scope" in caplog.text
    assert "ACCT-1002" not in response.model_dump_json() + caplog.text
    score = score_trace(case, response, [])
    assert score.tool_set_exact
    assert score.account_scope_ok is False
    assert summarize_traces([score])["account_scope_accuracy"] == 0


def test_unexpected_row_never_reaches_next_model_turn():
    warehouse = Mock()
    sql = f"{SELECT} WHERE account_id='ACCT-1001'"
    warehouse.execute_read_only.return_value = SqlQueryResult(
        executed_sql=sql,
        columns=("account_id",),
        rows=({"account_id": "ACCT-1002"},),
        row_count=1,
    )
    llm = Mock(model_name="test")
    llm.generate_turn.return_value = LlmTurnOutput(
        tool_calls=(
            ToolCallRequest(
                call_id="one", tool_name="query_warehouse_sql", arguments={"sql": sql}
            ),
        )
    )
    retry = Mock(model_name="second-model")
    agent = BoundedEnterpriseAgent(
        llm=llm,
        account_retry_llm=retry,
        role=Role.ANALYST,
        retriever=Mock(),
        warehouse=warehouse,
    )
    response = agent.run("What is the risk score for ACCT-1001?")
    assert response.stop_reason == AgentStopReason.BLOCKED
    warehouse.execute_read_only.assert_called_once_with(sql)
    llm.generate_turn.assert_called_once()
    retry.generate_turn.assert_not_called()
    assert "ACCT-1002" not in response.model_dump_json()
