"""Unit tests for GeminiEmbedder (mocked via respx) and LocalLexicalEmbedder."""

from __future__ import annotations

import json
import math

import httpx
import pytest
import respx
from pydantic import SecretStr

from enterprise_rag_assistant.embeddings import (
    GeminiEmbedder,
    LocalLexicalEmbedder,
    cosine_similarity,
    l2_normalize,
)


def test_l2_normalize_and_cosine_similarity() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert math.isclose(normed[0], 0.6, rel_tol=1e-6)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-6)
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)


def test_local_lexical_embedder_clusters_shared_topics() -> None:
    embedder = LocalLexicalEmbedder(dimensions=256)
    vecs = embedder.embed_texts(
        [
            "Macro tower outage credit for impacted subscribers.",
            "Outage recovery batch posts credits for tower incidents.",
            "International cruise ship maritime roaming data pass.",
        ]
    )
    same_topic = cosine_similarity(vecs[0], vecs[1])
    diff_topic = cosine_similarity(vecs[0], vecs[2])
    assert same_topic > diff_topic


@respx.mock
def test_gemini_embedder_uses_header_auth_batches_and_normalizes() -> None:
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-embedding-001:batchEmbedContents"
    )
    captured_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        # Return unnormalized vectors to verify client-side L2 normalization.
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [3.0, 4.0]} for _ in body["requests"]
                ]
            },
        )

    respx.post(endpoint).mock(side_effect=_handler)

    embedder = GeminiEmbedder(
        api_key=SecretStr("test-secret-key"),
        model="gemini-embedding-001",
        output_dimensionality=768,
        batch_size=2,
    )
    vectors = embedder.embed_texts(["chunk one", "chunk two", "chunk three"])

    assert len(vectors) == 3
    assert len(captured_requests) == 2  # Batch of 2 + batch of 1

    # Security: key must be in x-goog-api-key header, NEVER in URL query string.
    for req in captured_requests:
        assert req.headers["x-goog-api-key"] == "test-secret-key"
        assert "key=" not in str(req.url)
        payload = json.loads(req.content.decode("utf-8"))
        assert payload["requests"][0]["outputDimensionality"] == 768
        assert payload["requests"][0]["taskType"] == "SEMANTIC_SIMILARITY"

    # Matryoshka L2 normalization check.
    for vec in vectors:
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)


@respx.mock
def test_gemini_embedder_retries_on_429() -> None:
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-embedding-001:batchEmbedContents"
    )
    route = respx.post(endpoint).mock(
        side_effect=[
            httpx.Response(429, json={"error": {"message": "rate limited"}}),
            httpx.Response(200, json={"embeddings": [{"values": [0.0, 5.0]}]}),
        ]
    )

    embedder = GeminiEmbedder(api_key=SecretStr("test-secret-key"))
    vectors = embedder.embed_texts(["retry me"])
    assert route.call_count == 2
    assert math.isclose(vectors[0][1], 1.0, rel_tol=1e-6)


@respx.mock
def test_gemini_embedder_fails_fast_on_400() -> None:
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-embedding-001:batchEmbedContents"
    )
    bad_route = respx.post(endpoint).mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad payload"}})
    )
    embedder = GeminiEmbedder(api_key=SecretStr("test-secret-key"))
    with pytest.raises(httpx.HTTPStatusError):
        embedder.embed_texts(["bad input"])
    assert bad_route.call_count == 1
