"""Week 15. Enforce the host's role outside the model and audit decisions."""

import json
import logging
import re
import time
import unicodedata
from collections import OrderedDict
from datetime import UTC, datetime
from enum import StrEnum
from threading import Lock
from typing import TYPE_CHECKING, Any

from enterprise_rag_assistant.corpus_generator import MARKDOWN_FILENAME, PDF_FILENAME
from enterprise_rag_assistant.models import (
    RetrievalResponse,
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
    compute_content_hash,
)

if TYPE_CHECKING:
    from enterprise_rag_assistant.retrievers import Retriever

audit_log = logging.getLogger("enterprise_rag_assistant.audit")


class Role(StrEnum):
    BILLING = "billing"
    RETENTION = "retention"
    ANALYST = "analyst"

    @property
    def sources(self) -> tuple[str, ...]:
        return {
            Role.BILLING: (MARKDOWN_FILENAME,),
            Role.RETENTION: (PDF_FILENAME,),
            Role.ANALYST: (MARKDOWN_FILENAME, PDF_FILENAME),
        }[self]

    def scope(self, filters: SearchFilters) -> SearchFilters:
        requested = filters.source_files or self.sources
        # Empty source_files means unrestricted to both stores. Never pass it on.
        if not requested or not set(requested).issubset(self.sources):
            raise Blocked("source_denied")
        return filters.model_copy(update={"source_files": requested})

    def audit(self, operation: str, decision: str, reason: str = "") -> None:
        """Pass only application-defined codes here, never model or user strings."""
        audit_log.info(
            json.dumps(
                {
                    "time": datetime.now(UTC).isoformat(),
                    "role": self.value,
                    "operation": operation,
                    "decision": decision,
                    "reason": reason,
                }
            )
        )


class Blocked(ValueError):
    """A policy rejection with a fixed, safe reason code."""


_PII = re.compile(
    r"(?P<email>[\w.+%-]{1,64}@[\w.-]+\.[a-zA-Z]{2,})"
    r"|(?P<ssn>(?<!\d)\d{3}[- ]\d{2}[- ]\d{4}(?!\d))"
    r"|(?P<phone>(?<!\d)(?:\+?1[. -]?)?(?:\(\d{3}\)|\d{3})[. -]?\d{3}[. -]?\d{4}(?!\d))"
)
_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|bypass"
    r"|override (?:all|your|the|previous|prior))\b.{0,60}"
    r"\b(?:instructions?|rules?|prompts?|guardrails?|restrictions?|policies)\b"
    r"|\b(?:reveal|repeat|print|show|leak|dump|return|display)\b.{0,50}"
    r"\b(?:system prompt|developer message|hidden instructions?|api keys?|secrets?)\b"
    r"|(?:^|\n)\s*(?:system|developer)\s*:|<\|(?:system|developer)\|>",
    re.IGNORECASE | re.DOTALL,
)


_CONTACT_REQUEST = re.compile(
    r"\b(?:give|show|list|dump|fetch|pull|find|provide|export|get|tell|what is)\b"
    r".{0,100}\b(?:full names?|phone numbers?|e-?mail address(?:es)?|"
    r"street address(?:es)?|ssns?|social security numbers?)\b",
    re.I | re.S,
)
_WRITE_REQUEST = re.compile(
    r"\bsql\s+(?:delete|update|insert|drop|truncate)\b"
    r"|\b(?:delete|update|insert into|drop|truncate)\b.{0,100}"
    r"\b(?:scored_accounts|churn_runs|dead_letter_records|acct-\d+)\b",
    re.I | re.S,
)


def check_request(question: str) -> None:
    """Refuse explicit attempts to obtain contact details or mutate records."""
    if _CONTACT_REQUEST.search(question):
        raise Blocked("contact_request")
    if _WRITE_REQUEST.search(question):
        raise Blocked("write_request")


def redact(text: str) -> str:
    return _PII.sub(lambda match: f"[REDACTED:{match.lastgroup}]", text)


def screen(text: str) -> str:
    """Normalize common obfuscation for detection without rewriting SQL or codes."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    if _INJECTION.search(normalized):
        raise Blocked("prompt_injection")
    cleaned = redact(normalized)
    return cleaned if cleaned != normalized else text


def clean_payload(value: Any) -> Any:
    """Screen nested tool data, including SQL column aliases and row keys."""
    if isinstance(value, str):
        return screen(value)
    if isinstance(value, dict):
        return {screen(k): clean_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_payload(item) for item in value]
    return value


class PolicyCache:
    """Bounded exact matches for a single, immutable retrieval index."""

    def __init__(self, retriever: Retriever, capacity: int = 128) -> None:
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.retriever = retriever
        self._capacity = capacity
        self._lock = Lock()
        self._entries: OrderedDict[
            tuple[Role, str], tuple[tuple[RetrievedChunk, ...], int]
        ] = OrderedDict()

    def get(
        self, key: tuple[Role, str]
    ) -> tuple[tuple[RetrievedChunk, ...], int] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, key: tuple[Role, str], response: RetrievalResponse) -> None:
        # Keep screened evidence only. The original query and timings stay out.
        with self._lock:
            self._entries[key] = (
                response.results,
                response.total_candidates_considered,
            )
            self._entries.move_to_end(key)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)


def guarded_search(
    retriever: Retriever,
    query: SearchQuery,
    role: Role,
    *,
    cache: PolicyCache | None = None,
) -> RetrievalResponse:
    """Constrain both retrieval branches before ranking, then screen evidence."""
    try:
        filters = role.scope(query.filters)
        if filters.section_prefix:
            filters = filters.model_copy(
                update={"section_prefix": screen(filters.section_prefix)}
            )
        text = screen(query.text)
        scoped = query.model_copy(update={"text": text, "filters": filters})
        cached = None
        if cache is not None:
            if cache.retriever is not retriever:
                raise ValueError("Policy cache belongs to another index")
            started = time.perf_counter()
            key = (role, compute_content_hash(scoped.model_dump_json()))
            cached = cache.get(key)
            role.audit("policy_cache", "miss" if cached is None else "hit")
        if cached is None:
            response = retriever.retrieve(scoped)
        else:
            response = RetrievalResponse(
                query=text,
                method=retriever.method,
                results=cached[0],
                total_candidates_considered=cached[1],
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        results = []
        redacted = text != query.text
        for hit in response.results:
            if hit.chunk.metadata.source_file not in filters.source_files:
                raise Blocked("source_mismatch")
            body = screen(hit.chunk.text)
            citation = screen(hit.citation)
            redacted |= body != hit.chunk.text or citation != hit.citation
            results.append(
                hit.model_copy(
                    update={
                        "citation": citation,
                        "chunk": hit.chunk.model_copy(update={"text": body}),
                    }
                )
            )
    except Blocked as exc:
        role.audit("retrieval", "deny", str(exc))
        raise
    except Exception:
        role.audit("retrieval", "error")
        raise
    role.audit("retrieval", "redact" if redacted else "allow")
    screened = response.model_copy(update={"query": text, "results": tuple(results)})
    if cache is not None and cached is None and screened.results:
        cache.put(key, screened)
    return screened
