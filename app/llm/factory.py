"""Builds LLM clients from config and adds provider fallback.

Fallback pattern: try the primary provider; if it fails with a *retryable*
error (timeout, 429, 5xx, overloaded) after the SDK's own retries, try the next
provider. Non-retryable errors (bad request, auth) are raised immediately -
another provider would most likely fail the same way.
"""

import logging
from collections.abc import AsyncIterator
from typing import Literal

from app.config import Provider, Settings, get_settings
from app.llm.anthropic_client import AnthropicClient
from app.llm.base import LLMClient, LLMError, LLMResponse, Message, StreamChunk, ToolSpec
from app.llm.openai_compat import OpenAICompatClient

log = logging.getLogger(__name__)
Tier = Literal["main", "fast"]

# Per-provider default models: (main, fast). `.env` overrides the primary provider's pair.
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "groq": ("openai/gpt-oss-120b", "openai/gpt-oss-20b"),
    "gemini": ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite"),
    "openai": ("gpt-5-mini", "gpt-5-nano"),  # set your own in .env if you use OpenAI
    "anthropic": ("claude-opus-5-5", "claude-haiku-5-5"),
}


def _key(settings: Settings, provider: Provider) -> str:
    return getattr(settings, f"{provider}_api_key")


def build_client(
    provider: Provider, tier: Tier = "main", settings: Settings | None = None
) -> LLMClient:
    s = settings or get_settings()
    main, fast = DEFAULT_MODELS[provider]
    if provider == s.llm_provider:
        main, fast = s.llm_model, s.llm_fast_model
    model = main if tier == "main" else fast
    if provider == "anthropic":
        return AnthropicClient(
            _key(s, provider), model, timeout_s=s.llm_timeout_s, max_retries=s.llm_max_retries
        )
    return OpenAICompatClient(
        provider, _key(s, provider), model, timeout_s=s.llm_timeout_s, max_retries=s.llm_max_retries
    )


class FallbackClient:
    """An LLMClient that wraps several clients and tries them in order."""

    def __init__(self, clients: list[LLMClient]):
        if not clients:
            raise ValueError("FallbackClient needs at least one client")
        self.clients = clients
        self.provider = clients[0].provider
        self.default_model = clients[0].default_model

    async def complete(self, messages: list[Message], **kwargs) -> LLMResponse:
        # A model name is provider-specific, so it only applies to the primary.
        model = kwargs.pop("model", None)
        last_error: LLMError | None = None
        for i, client in enumerate(self.clients):
            try:
                return await client.complete(messages, model=model if i == 0 else None, **kwargs)
            except LLMError as e:
                if not e.retryable:
                    raise
                log.warning("LLM provider %s failed, falling back: %s", client.provider, e)
                last_error = e
        raise last_error  # type: ignore[misc]

    async def stream(self, messages: list[Message], **kwargs) -> AsyncIterator[StreamChunk]:
        # We can only fall back if nothing has been sent to the user yet -
        # switching providers mid-answer would produce a garbled response.
        model = kwargs.pop("model", None)
        last_error: LLMError | None = None
        for i, client in enumerate(self.clients):
            started = False
            try:
                async for chunk in client.stream(
                    messages, model=model if i == 0 else None, **kwargs
                ):
                    started = True
                    yield chunk
                return
            except LLMError as e:
                if started or not e.retryable:
                    raise
                log.warning(
                    "LLM provider %s failed before streaming, falling back: %s", client.provider, e
                )
                last_error = e
        raise last_error  # type: ignore[misc]


def get_llm(tier: Tier = "main", settings: Settings | None = None) -> FallbackClient:
    """Primary provider + configured fallbacks that have an API key."""
    s = settings or get_settings()
    providers = [s.llm_provider] + [p for p in s.llm_fallback_providers if p != s.llm_provider]
    clients = [build_client(p, tier, s) for p in providers if _key(s, p)]
    return FallbackClient(clients)


# Re-exported for convenience
__all__ = ["DEFAULT_MODELS", "FallbackClient", "build_client", "get_llm", "ToolSpec"]
