"""Offline unit tests for GeminiToolLLM HTTP wire format & schema sanitization."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import SecretStr

from enterprise_rag_assistant.agent import SearchPolicyDocsInput
from enterprise_rag_assistant.llm import (
    ConversationMessage,
    GeminiToolLLM,
    sanitize_schema_for_gemini,
)
from enterprise_rag_assistant.models import (
    ToolCallRequest,
    ToolDefinition,
    ToolExecutionResult,
)


def test_sanitize_schema_for_gemini_cleans_pydantic_v2_schema() -> None:
    raw = SearchPolicyDocsInput.model_json_schema()
    cleaned = sanitize_schema_for_gemini(raw)

    assert "title" not in cleaned
    assert "additionalProperties" not in cleaned
    assert cleaned["type"] == "object"
    assert cleaned["properties"]["query"]["type"] == "string"
    # Nullable optional field collapsed from anyOf -> type + nullable
    assert cleaned["properties"]["source_file"]["type"] == "string"
    assert cleaned["properties"]["source_file"]["nullable"] is True
    assert cleaned["properties"]["has_table"]["type"] == "boolean"
    assert cleaned["properties"]["has_table"]["nullable"] is True


@respx.mock
def test_gemini_tool_llm_uses_header_auth_and_parses_function_calls() -> None:
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    endpoint = f"{base_url}/models/gemini-2.5-flash:generateContent"

    route = respx.post(endpoint).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "id": "call_abc123",
                                        "name": "query_warehouse_sql",
                                        "args": {
                                            "sql": "SELECT COUNT(*) FROM churn_runs"
                                        },
                                    },
                                    "thoughtSignature": "sig-token-xyz",
                                }
                            ],
                        }
                    }
                ]
            },
        )
    )

    llm = GeminiToolLLM(
        api_key=SecretStr("super-secret-test-key"),
        model="gemini-2.5-flash",
        base_url=base_url,
    )
    tool_def = ToolDefinition(
        name="query_warehouse_sql",
        description="Run safe read-only SQL",
        parameters_schema={
            "type": "object",
            "properties": {"sql": {"type": "string"}},
            "required": ["sql"],
        },
    )

    turn = llm.generate_turn(
        system_prompt="You are a grounded assistant.",
        messages=[ConversationMessage(role="user", content="How many churn runs?")],
        tools=[tool_def],
    )

    assert route.called
    sent_request = route.calls[0].request
    assert sent_request.headers["x-goog-api-key"] == "super-secret-test-key"
    assert "super-secret-test-key" not in str(sent_request.url)

    sent_body = json.loads(sent_request.content.decode("utf-8"))
    assert sent_body["tools"][0]["functionDeclarations"][0]["name"] == (
        "query_warehouse_sql"
    )
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].call_id == "call_abc123"
    assert turn.tool_calls[0].thought_signature == "sig-token-xyz"
    assert turn.tool_calls[0].tool_name == "query_warehouse_sql"
    assert turn.tool_calls[0].arguments["sql"] == "SELECT COUNT(*) FROM churn_runs"


@respx.mock
def test_gemini_tool_llm_encodes_tool_responses_and_fails_fast_on_400() -> None:
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    endpoint = f"{base_url}/models/gemini-2.5-flash:generateContent"

    route = respx.post(endpoint).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "There are 2 churn runs."}],
                            }
                        }
                    ]
                },
            ),
            httpx.Response(400, json={"error": {"message": "Bad schema"}}),
        ]
    )

    llm = GeminiToolLLM(
        api_key=SecretStr("secret"),
        model="gemini-2.5-flash",
        base_url=base_url,
    )
    messages = [
        ConversationMessage(role="user", content="How many runs?"),
        ConversationMessage(
            role="assistant",
            tool_calls=(
                ToolCallRequest(
                    call_id="call_abc123",
                    tool_name="query_warehouse_sql",
                    arguments={"sql": "SELECT COUNT(*) FROM churn_runs"},
                    thought_signature="sig-token-xyz",
                ),
            ),
        ),
        ConversationMessage(
            role="tool",
            tool_results=(
                ToolExecutionResult(
                    call_id="call_abc123",
                    tool_name="query_warehouse_sql",
                    ok=True,
                    output={"row_count": 1, "rows": [{"cnt": 2}]},
                ),
            ),
        ),
    ]

    turn = llm.generate_turn(
        system_prompt="System",
        messages=messages,
        tools=[],
    )
    assert turn.text == "There are 2 churn runs."
    assert turn.tool_calls == ()

    # Verify Gemini 3.x thoughtSignature and call id were echoed back verbatim
    body = json.loads(route.calls[0].request.content.decode("utf-8"))
    model_part = body["contents"][1]["parts"][0]
    assert model_part["thoughtSignature"] == "sig-token-xyz"
    assert model_part["functionCall"]["id"] == "call_abc123"
    tool_part = body["contents"][2]["parts"][0]
    assert tool_part["functionResponse"]["id"] == "call_abc123"

    # 400 Bad Request must NOT retry — fails fast
    with pytest.raises(httpx.HTTPStatusError):
        llm.generate_turn(system_prompt="System", messages=messages, tools=[])
