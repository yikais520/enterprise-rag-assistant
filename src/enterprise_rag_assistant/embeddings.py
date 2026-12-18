"""Embedding providers behind a typed Protocol: Gemini API + Offline Lexical fallback.

Key engineering practices demonstrated here:
1. Auth via `x-goog-api-key` HTTP header (NEVER `?key=` query string, which leaks
   secrets into HTTP access logs and error URLs).
2. `tenacity` exponential backoff with jitter on transient 429 / 5xx / timeout errors.
3. Strict Pydantic v2 validation of upstream JSON responses.
4. L2 normalization after Matryoshka dimension truncation (`outputDimensionality=768`)
   so cosine similarity equals a fast dot product.
5. Zero-dependency `LocalLexicalEmbedder` so `pytest` and GitHub Actions CI run
   deterministically with zero network calls or API secrets.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Sequence
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "can",
        "may",
        "will",
        "must",
        "when",
        "where",
        "which",
        "their",
        "they",
        "into",
        "onto",
        "than",
        "then",
        "more",
        "less",
        "all",
        "any",
        "per",
        "one",
        "two",
        "within",
        "under",
        "after",
        "before",
        "without",
        "through",
        "during",
        "should",
    }
)


class Embedder(Protocol):
    """Common interface for any dense embedding provider."""

    model_name: str

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalized dense vector per input text."""
        ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Scale a vector to unit L2 norm (safe on zero vectors)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors in [-1.0, 1.0]."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        )
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class _GeminiEmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    values: list[float] = Field(..., min_length=1)


class _GeminiBatchEmbedResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    embeddings: list[_GeminiEmbeddingItem]


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Retry only transient network failures, rate limits (429), and 5xx errors."""
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return False


class GeminiEmbedder:
    """Google Gemini Embeddings REST client (`batchEmbedContents`)."""

    def __init__(
        self,
        api_key: SecretStr,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = 50,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 30.0,
        task_type: str = "SEMANTIC_SIMILARITY",
        client: httpx.Client | None = None,
    ) -> None:
        raw_key = api_key.get_secret_value().strip()
        if not raw_key:
            raise ValueError("Gemini API key cannot be empty.")
        self._api_key = api_key
        self.model_name = model
        self._output_dimensionality = output_dimensionality
        self._batch_size = batch_size
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._task_type = task_type
        self._external_client = client

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in rate-limit-friendly batches."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        if self._external_client is not None:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                all_vectors.extend(self._embed_batch(self._external_client, batch))
            return all_vectors

        with httpx.Client(timeout=self._timeout_seconds) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                all_vectors.extend(self._embed_batch(client, batch))
        return all_vectors

    @retry(
        retry=retry_if_exception(_is_retryable_http_error),
        wait=wait_exponential_jitter(initial=1.0, max=16.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _embed_batch(
        self, client: httpx.Client, batch: Sequence[str]
    ) -> list[list[float]]:
        """POST one batch to Gemini `:batchEmbedContents` with header-based auth."""
        endpoint = f"{self._base_url}/models/{self.model_name}:batchEmbedContents"
        model_resource = f"models/{self.model_name}"
        payload = {
            "requests": [
                {
                    "model": model_resource,
                    "content": {"parts": [{"text": text}]},
                    "taskType": self._task_type,
                    "outputDimensionality": self._output_dimensionality,
                }
                for text in batch
            ]
        }
        # Security: send key in header, never in URL query string.
        headers = {
            "x-goog-api-key": self._api_key.get_secret_value(),
            "Content-Type": "application/json",
        }

        response = client.post(endpoint, json=payload, headers=headers)
        response.raise_for_status()
        parsed = _GeminiBatchEmbedResponse.model_validate(response.json())
        if len(parsed.embeddings) != len(batch):
            raise ValueError(
                f"Expected {len(batch)} embeddings, got {len(parsed.embeddings)}."
            )

        logger.info(
            "Embedded batch of %d texts via %s (%d dims)",
            len(batch),
            self.model_name,
            self._output_dimensionality,
        )
        # Re-normalize after Matryoshka truncation (<3072 dims) per Gemini docs.
        return [l2_normalize(item.values) for item in parsed.embeddings]


class LocalLexicalEmbedder:
    """Deterministic, zero-network hashed bag-of-tokens embedder for CI & unit tests.

    Not a substitute for neural embeddings in production, but preserves real lexical
    topic overlap (shared domain nouns & character n-grams -> higher cosine similarity)
    so unit tests and offline demos run reproducibly without API keys.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be >= 16.")
        self._dimensions = dimensions
        self.model_name = f"local-lexical-hash-{dimensions}"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Hash stopword-filtered words and 4-char stems into L2-normalized vectors."""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        tokens = [
            tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS
        ]
        if not tokens:
            return vec

        for tok in tokens:
            self._add_feature(vec, f"w:{tok}", 2.0)
            if len(tok) >= 4:
                self._add_feature(vec, f"p:{tok[:4]}", 1.0)
        return l2_normalize(vec)

    def _add_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % self._dimensions
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight
