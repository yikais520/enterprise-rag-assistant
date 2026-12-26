"""Tool-calling LLM abstraction: Native Gemini Function Calling + Offline CI fallback.

Design principles:
- Uses `httpx` + `tenacity` with `x-goog-api-key` header auth (matching GeminiEmbedder,
  zero extra SDK bloat, never leaks secrets in URLs or logs).
- Sanitizes Pydantic v2 JSON schemas into Gemini's OpenAPI-subset `functionDeclarations`
  format so strict tool schemas work reliably without runtime 400 errors.
- Provides `OfflineRuleAgentLLM` behind the same `ToolCallingLLM` protocol so CI and
  offline demos exercise the full multi-turn tool-calling control loop.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from enterprise_rag_assistant.account_scope import ACCOUNT_ID, requested_accounts
from enterprise_rag_assistant.models import (
    ToolCallRequest,
    ToolDefinition,
    ToolExecutionResult,
)
from enterprise_rag_assistant.usage import TurnUsage

logger = logging.getLogger(__name__)


class ConversationMessage(BaseModel):
    """Normalized turn in the agent's multi-step tool-calling conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user", "assistant", "tool"]
    content: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()
    tool_results: tuple[ToolExecutionResult, ...] = ()


class LlmTurnOutput(BaseModel):
    """Structured model output for a single reasoning/tool-selection turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str | None = None
    usage: TurnUsage | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()


class ToolCallingLLM(Protocol):
    """Common interface for any LLM capable of structured function/tool calling."""

    model_name: str

    def generate_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
    ) -> LlmTurnOutput:
        """Produce either tool call requests or a final grounded text response."""
        ...


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return False


retry_generation = retry(
    retry=retry_if_exception(_is_retryable_http_error),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1.0, max=12.0),
    reraise=True,
)


def sanitize_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert Pydantic v2 JSON Schema into Gemini's OpenAPI-subset schema.

    Strips unsupported keywords (`additionalProperties`, `title`, `$defs`, `default`)
    and collapses Pydantic's nullable `anyOf: [{type: T}, {type: "null"}]` into
    `{type: T, nullable: true}`.
    """
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = [
            branch
            for branch in schema["anyOf"]
            if isinstance(branch, dict) and branch.get("type") != "null"
        ]
        if len(non_null) == 1:
            merged = sanitize_schema_for_gemini(non_null[0])
            merged["nullable"] = True
            if "description" in schema and "description" not in merged:
                merged["description"] = schema["description"]
            return merged

    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in {"title", "additionalProperties", "$defs", "default"}:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned["properties"] = {
                prop_name: sanitize_schema_for_gemini(prop_schema)
                for prop_name, prop_schema in value.items()
                if isinstance(prop_schema, dict)
            }
        elif key == "items" and isinstance(value, dict):
            cleaned["items"] = sanitize_schema_for_gemini(value)
        else:
            cleaned[key] = value
    return cleaned


class NoCandidatesError(ValueError):
    """An empty generation may still carry prompt usage."""

    def __init__(self, usage: TurnUsage | None) -> None:
        super().__init__("Gemini generateContent returned no candidates.")
        self.usage = usage


class GeminiToolLLM:
    """Native Google Gemini `generateContent` client with structured tool calling."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self.model_name = model
        self._temperature = temperature
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport

    def retry_client(self, model: str | None) -> GeminiToolLLM | None:
        """Keep the same endpoint and cancellable transport when escalating."""
        if model is None:
            model = (
                "gemini-3.6-flash" if self.model_name == "gemini-3.5-flash-lite" else ""
            )
        if not model.strip() or model.strip() == self.model_name:
            return None
        return type(self)(
            api_key=self._api_key,
            model=model.strip(),
            temperature=self._temperature,
            base_url=self._base_url,
            timeout_seconds=self._timeout,
            transport=self._transport,
        )

    def _encode_messages(
        self, messages: Sequence[ConversationMessage]
    ) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "user":
                contents.append(
                    {"role": "user", "parts": [{"text": msg.content or ""}]}
                )
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for call in msg.tool_calls:
                    fc_payload: dict[str, Any] = {
                        "name": call.tool_name,
                        "args": call.arguments,
                    }
                    if call.call_id.startswith("call_"):
                        fc_payload["id"] = call.call_id
                    part_dict: dict[str, Any] = {"functionCall": fc_payload}
                    if call.thought_signature is not None:
                        part_dict["thoughtSignature"] = call.thought_signature
                    parts.append(part_dict)
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                tool_parts: list[dict[str, Any]] = []
                for res in msg.tool_results:
                    fr_payload: dict[str, Any] = {
                        "name": res.tool_name,
                        "response": {
                            "ok": res.ok,
                            "output": res.output,
                            "error": res.error,
                        },
                    }
                    if res.call_id.startswith("call_"):
                        fr_payload["id"] = res.call_id
                    tool_parts.append({"functionResponse": fr_payload})
                if tool_parts:
                    contents.append({"role": "user", "parts": tool_parts})
        return contents

    def _encode_tools(self, tools: Sequence[ToolDefinition]) -> list[dict[str, Any]]:
        if not tools:
            return []
        declarations = [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": sanitize_schema_for_gemini(tool.parameters_schema),
            }
            for tool in tools
        ]
        return [{"functionDeclarations": declarations}]

    def _generation_request(self, payload: dict[str, Any]) -> httpx.Request:
        return httpx.Request(
            "POST",
            f"{self._base_url}/models/{self.model_name}:generateContent",
            headers={"x-goog-api-key": self._api_key.get_secret_value()},
            json=payload,
        )

    def _generate_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            return self._post_generate(client, payload)

    @retry_generation
    def _post_generate(
        self, client: httpx.Client, payload: dict[str, Any]
    ) -> dict[str, Any]:
        response = client.send(self._generation_request(payload))
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data

    def generate_structured[T: BaseModel](
        self, *, instruction: str, prompt: str, schema: type[T]
    ) -> T:
        """Request one tool-free JSON response and validate it locally."""
        payload = {
            "systemInstruction": {"parts": [{"text": instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema.model_json_schema(),
            },
        }
        raw = self._generate_content(payload)
        candidates = raw.get("candidates")
        if not candidates or candidates[0].get("finishReason") != "STOP":
            raise ValueError("Incomplete or blocked structured response")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return schema.model_validate_json(text, strict=True)

    def generate_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
    ) -> LlmTurnOutput:
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": self._encode_messages(messages),
            "generationConfig": {"temperature": self._temperature},
        }
        encoded_tools = self._encode_tools(tools)
        if encoded_tools:
            payload["tools"] = encoded_tools

        raw = self._generate_content(payload)

        usage = TurnUsage.from_gemini(raw.get("usageMetadata"))
        candidates = raw.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise NoCandidatesError(usage)

        content = candidates[0].get("content", {})
        parts = content.get("parts", [])
        text_chunks: list[str] = []
        calls: list[ToolCallRequest] = []

        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if "text" in part and isinstance(part["text"], str):
                cleaned = part["text"].strip()
                if cleaned:
                    text_chunks.append(cleaned)
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                name = str(fc.get("name", "")).strip()
                args = fc.get("args", {})
                raw_id = fc.get("id")
                call_id = (
                    str(raw_id)
                    if isinstance(raw_id, str) and raw_id.strip()
                    else f"gemini-call-{len(messages)}-{idx}"
                )
                thought_sig = part.get("thoughtSignature")
                if name:
                    calls.append(
                        ToolCallRequest(
                            call_id=call_id,
                            tool_name=name,
                            arguments=args if isinstance(args, dict) else {},
                            thought_signature=(
                                str(thought_sig)
                                if isinstance(thought_sig, str)
                                else None
                            ),
                        )
                    )

        combined_text = "\n".join(text_chunks) if text_chunks else None
        return LlmTurnOutput(text=combined_text, tool_calls=tuple(calls), usage=usage)


class OfflineRuleAgentLLM:
    """Deterministic multi-turn tool-calling LLM for offline demos & GitHub CI.

    Exercises the exact same tool-selection, schema-lookup, SQL-execution, and
    grounded-synthesis loop as `GeminiToolLLM` without requiring external API keys.
    """

    model_name: str = "offline-rule-agent-v1"

    def __init__(self, *, full_snippets: bool = False) -> None:
        self._full_snippets = full_snippets

    _SQL_KEYWORDS: tuple[str, ...] = (
        "account",
        "accounts",
        "region",
        "west",
        "south",
        "north",
        "east",
        "churn",
        "arpu",
        "revenue",
        "flagged",
        "run",
        "dead letter",
        "dead_letter",
        "dlq",
        "how many",
        "which",
        "platinum",
        "gold",
        "smb-flex",
    )

    def _needs_sql(self, question: str) -> bool:
        lowered = question.lower()
        return bool(ACCOUNT_ID.search(question)) or any(
            kw in lowered for kw in self._SQL_KEYWORDS
        )

    def _policy_query(self, question: str) -> str:
        """Generalize only the account ID in a search of shared policy documents."""
        query, count = ACCOUNT_ID.subn("subscriber", question)
        if (
            count
            and re.search(r"\bretention (?:bill )?credit\b", query, re.I)
            and re.search(r"\b(?:eligible|eligibility|qualify|can|may)\b", query, re.I)
        ):
            query += (
                " Check eligibility prerequisites and disqualifying policy exceptions."
            )
        return query

    def _build_offline_sql(self, question: str) -> str:
        lowered = question.lower()
        # Only the fixed ACCT- prefix and ASCII digits can enter these literals.
        ids = requested_accounts(question)
        literals = ", ".join(f"'{account}'" for account in sorted(ids))
        account_filter = f"account_id IN ({literals})" if ids else ""
        if (
            "dead" in lowered
            or "dlq" in lowered
            or "quarantine" in lowered
            or (ids and "missing from" in lowered and "churn" in lowered)
        ):
            where = f" WHERE {account_filter}" if account_filter else ""
            return (
                "SELECT dlq_id, run_id, request_id, account_id, error_summary, status "
                f"FROM dead_letter_records{where} ORDER BY dlq_id DESC LIMIT 10"
            )
        if not ids and (
            "batch" in lowered or "churn_runs" in lowered or "latest run" in lowered
        ):
            return (
                "SELECT run_id, generated_at, total_processed, flagged_count, "
                "dead_letter_count, total_annual_rev_at_risk "
                "FROM churn_runs ORDER BY run_id DESC LIMIT 5"
            )

        conditions = ["run_id = (SELECT MAX(run_id) FROM churn_runs)"]
        if account_filter:
            conditions.append(account_filter)
        for region in ("West", "South", "North", "East"):
            if region.lower() in lowered:
                conditions.append(f"region = '{region}'")
                break
        for tier in ("Platinum", "Gold", "Silver", "Bronze", "Prepaid", "SMB-Flex"):
            if tier.lower() in lowered:
                conditions.append(f"plan_tier = '{tier}'")
                break
        if "high" in lowered or "critical" in lowered or "flagged" in lowered:
            conditions.append("risk_tier = 'HIGH'")

        where_clause = " AND ".join(conditions)
        return (
            "SELECT account_id, plan_tier, region, tenure_months, monthly_arpu, "
            "churn_probability, risk_tier, annual_rev_at_risk, "
            "last_credit_days_ago, eip_days_past_due "
            f"FROM scored_accounts WHERE {where_clause} "
            "ORDER BY churn_probability DESC LIMIT 10"
        )

    def generate_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition],
    ) -> LlmTurnOutput:
        _ = system_prompt
        available = {t.name for t in tools}
        question = next(
            (m.content for m in messages if m.role == "user" and m.content),
            "",
        )

        executed_tools: list[ToolExecutionResult] = [
            res for msg in messages if msg.role == "tool" for res in msg.tool_results
        ]
        executed_names = {r.tool_name for r in executed_tools}

        # Step 1: retrieve relevant policy clauses (and inspect schema if SQL needed)
        if not executed_names:
            first_calls: list[ToolCallRequest] = []
            if "search_policy_docs" in available:
                first_calls.append(
                    ToolCallRequest(
                        call_id="offline-call-1",
                        tool_name="search_policy_docs",
                        arguments={"query": self._policy_query(question), "top_k": 3},
                    )
                )
            if self._needs_sql(question) and "list_warehouse_schema" in available:
                first_calls.append(
                    ToolCallRequest(
                        call_id="offline-call-2",
                        tool_name="list_warehouse_schema",
                        arguments={},
                    )
                )
            if first_calls:
                return LlmTurnOutput(
                    text="Gathering policy rules and warehouse schema.",
                    tool_calls=tuple(first_calls),
                )

        # Step 2: if schema inspected and SQL not run yet, execute read-only SQL
        if (
            "list_warehouse_schema" in executed_names
            and "query_warehouse_sql" not in executed_names
            and "query_warehouse_sql" in available
        ):
            sql = self._build_offline_sql(question)
            return LlmTurnOutput(
                text="Querying analytical warehouse with read-only SQL.",
                tool_calls=(
                    ToolCallRequest(
                        call_id="offline-call-3",
                        tool_name="query_warehouse_sql",
                        arguments={"sql": sql},
                    ),
                ),
            )

        # Step 3: synthesize deterministic grounded answer from gathered evidence
        lines = ["Grounded Summary (offline synthesis):"]
        for res in executed_tools:
            if res.tool_name == "query_warehouse_sql" and res.ok:
                rows = res.output.get("rows", [])
                lines.append(
                    f"- Warehouse SQL returned {len(rows)} row(s): "
                    f"`{res.output.get('executed_sql', '')}`"
                )
                for row in rows[:5]:
                    summary = ", ".join(f"{k}={v}" for k, v in row.items())
                    lines.append(f"  - {summary}")
            elif res.tool_name == "search_policy_docs" and res.ok:
                hits = res.output.get("results", [])
                if hits:
                    lines.append("- Relevant policy citations:")
                    for hit in hits[:3]:
                        text = str(hit.get("text", "")).replace("\n", " ")
                        snippet = text if self._full_snippets else text[:180] + "..."
                        lines.append(f"  - {hit.get('citation')}: {snippet}")

        return LlmTurnOutput(text="\n".join(lines), tool_calls=())
