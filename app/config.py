"""Central configuration, loaded from environment variables / .env.

pydantic-settings validates types at startup, so a typo in .env fails fast
instead of causing a confusing error deep inside a request.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["groq", "gemini", "openai", "anthropic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider keys (empty string = not configured)
    groq_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Main + fast model. Fallback providers are tried in order if the main one fails.
    llm_provider: Provider = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fast_model: str = "openai/gpt-oss-20b"
    llm_fallback_providers: list[Provider] = ["gemini"]

    # Network behaviour: fail fast, retry a little. A hung request is worse than an error.
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2

    docqa_api_key: str = "change-me"

    # Vector storage (defaults match docker-compose.yml)
    database_url: str = "postgresql://docqa:docqa@localhost:5432/docqa"
    qdrant_url: str = "http://localhost:6333"
    vector_store: Literal["pgvector", "qdrant"] = "pgvector"

    # Embeddings: changing the model changes `dim` -> documents must be re-ingested
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384


@lru_cache
def get_settings() -> Settings:
    return Settings()
