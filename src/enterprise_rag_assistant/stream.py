"""Week 16. Local POST endpoint for progress and one screened SSE answer."""

import argparse
import logging
from collections.abc import Sequence
from contextlib import closing
from typing import Any

import anyio
import httpx
import uvicorn
from sse_starlette import EventSourceResponse, JSONServerSentEvent
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import Message

from enterprise_rag_assistant.agent import BoundedEnterpriseAgent, Progress
from enterprise_rag_assistant.config import RagSettings
from enterprise_rag_assistant.corpus_generator import (
    DEFAULT_RAW_DIR,
    MARKDOWN_FILENAME,
    PDF_FILENAME,
)
from enterprise_rag_assistant.embeddings import LocalLexicalEmbedder
from enterprise_rag_assistant.guardrails import PolicyCache, audit_log
from enterprise_rag_assistant.llm import (
    GeminiToolLLM,
    OfflineRuleAgentLLM,
    ToolCallingLLM,
    retry_generation,
)
from enterprise_rag_assistant.models import RetrievalMethod
from enterprise_rag_assistant.rerankers import LexicalCrossEncoderReranker
from enterprise_rag_assistant.retrieval_eval import build_retrieval_suite, ingest_corpus
from enterprise_rag_assistant.sql_engine import SQLiteWarehouseExecutor
from enterprise_rag_assistant.store import InMemoryChunkStore


class StreamingGemini(GeminiToolLLM):
    """The sync agent runs in an AnyIO worker. Keep HTTP in the SSE cancel scope."""

    def _generate_content(self, payload: dict[str, Any]) -> dict[str, Any]:
        return anyio.from_thread.run(self._send, payload)

    @retry_generation
    async def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.send(self._generation_request(payload))
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        return data


def create_app(agent: BoundedEnterpriseAgent) -> Starlette:
    async def stream(request: Request) -> Response:
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"error": "Expected application/json"}, status_code=415)
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)
        question = body.get("question") if isinstance(body, dict) else None
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > 4000
        ):
            return JSONResponse({"error": "Invalid question"}, status_code=400)

        sender, receiver = anyio.create_memory_object_stream[JSONServerSentEvent](0)
        generation_finished = False

        def report(stage: Progress) -> None:
            # A disconnect must stop the next tool or model turn, too.
            anyio.from_thread.check_cancelled()
            event = JSONServerSentEvent(event="progress", data={"stage": stage})
            anyio.from_thread.run(sender.send, event)

        async def produce() -> None:
            nonlocal generation_finished
            async with sender:
                try:
                    result = await anyio.to_thread.run_sync(
                        lambda: agent.run(question, progress=report)
                    )
                except Exception:
                    generation_finished = True
                    agent.role.audit("stream", "deny", "agent_error")
                    await sender.send(
                        JSONServerSentEvent(
                            event="error", data={"error": "Request failed"}
                        )
                    )
                    return
                generation_finished = True
                await sender.send(
                    JSONServerSentEvent(event="answer", data={"answer": result.answer})
                )

        async def disconnected(message: Message) -> None:
            # ASGI can also report disconnect after a successful response.
            if message["type"] == "http.disconnect" and not generation_finished:
                agent.role.audit("stream", "client_disconnected")

        # EventSourceResponse listens for http.disconnect concurrently and
        # cancels produce(), including its in-flight async HTTP request.
        return EventSourceResponse(
            receiver,
            data_sender_callable=produce,
            client_close_handler_callable=disconnected,
            send_timeout=15,
        )

    return Starlette(
        routes=[Route("/ask", stream, methods=["POST"])],
        middleware=[
            Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
        ],
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live-agent", action="store_true", help="Use Gemini generation"
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    audit_log.setLevel(logging.INFO)
    settings = RagSettings()
    llm: ToolCallingLLM = OfflineRuleAgentLLM()
    if args.live_agent:
        if not settings.gemini_api_key:
            parser.error("--live-agent requires RAG_GEMINI_API_KEY")
        llm = StreamingGemini(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            base_url=settings.gemini_api_base_url,
            timeout_seconds=settings.http_timeout_seconds,
        )
    store = InMemoryChunkStore()
    embedder = LocalLexicalEmbedder()
    ingest_corpus(
        DEFAULT_RAW_DIR / PDF_FILENAME,
        DEFAULT_RAW_DIR / MARKDOWN_FILENAME,
        embedder=embedder,
        store=store,
        sources=settings.role.sources,
    )
    retrievers = build_retrieval_suite(
        store, embedder=embedder, reranker=LexicalCrossEncoderReranker()
    )
    retriever = retrievers[RetrievalMethod.HYBRID_RERANK]
    with closing(SQLiteWarehouseExecutor(max_rows=settings.sql_max_rows)) as warehouse:
        agent = BoundedEnterpriseAgent(
            llm=llm,
            role=settings.role,
            warehouse=warehouse,
            retriever=retriever,
            policy_cache=PolicyCache(retriever),
            max_iterations=settings.agent_max_iterations,
            max_tool_calls=settings.agent_max_tool_calls,
        )
        uvicorn.run(
            create_app(agent), host="127.0.0.1", port=args.port, access_log=False
        )


if __name__ == "__main__":
    main()
