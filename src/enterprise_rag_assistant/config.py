"""Typed environment configuration using pydantic-settings (SecretStr protected).

Follows the same Month 2 security boundary as Repo 1:
- API keys are wrapped in `SecretStr` so they never appear in logs or tracebacks.
- `.env` loading is disabled automatically when `RAG_ENVIRONMENT=production`.
"""

from __future__ import annotations

import os
from enum import StrEnum

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from enterprise_rag_assistant.guardrails import Role


class Environment(StrEnum):
    """Runtime deployment environment."""

    LOCAL = "local"
    STAGING = "staging"
    PRODUCTION = "production"


def _resolve_env_file() -> str | None:
    """Disable local .env loading in production so secrets come from IAM/Vault."""
    if os.getenv("RAG_ENVIRONMENT", "local").lower() == Environment.PRODUCTION:
        return None
    return ".env"


class RagSettings(BaseSettings):
    """Validated runtime settings for parsing, embeddings, and retrieval."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=_resolve_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    role: Role = Role.BILLING
    environment: Environment = Environment.LOCAL
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("RAG_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, ge=64, le=3072)
    embedding_batch_size: int = Field(default=50, ge=1, le=100)
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = Field(default=32, ge=1, le=128)
    llm_model: str = "gemini-3.5-flash-lite"
    account_retry_model: str | None = None
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    agent_max_iterations: int = Field(default=5, ge=1, le=12)
    agent_max_tool_calls: int = Field(default=8, ge=1, le=20)
    sql_max_rows: int = Field(default=50, ge=1, le=500)
    sql_statement_timeout_ms: int = Field(default=3000, ge=250, le=30000)
    http_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)
    database_url: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("RAG_DATABASE_URL", "DATABASE_URL"),
    )
    db_pool_min_size: int = Field(default=1, ge=1, le=10)
    db_pool_max_size: int = Field(default=5, ge=1, le=20)
