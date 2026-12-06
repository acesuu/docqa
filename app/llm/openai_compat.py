"""Adapter for any OpenAI-compatible Chat Completions API.

Groq, Gemini, OpenAI (and Ollama, vLLM, Together, ...) all speak this protocol,
so one adapter + a different `base_url` covers them all.

Reliability: the SDK already retries 408/409/429/5xx and connection errors with
exponential backoff (`max_retries`). We add a hard `timeout` so a stuck request
can't hang an API worker, and convert SDK errors to our own `LLMError`.
"""

import json
import time
from collections.abc import AsyncIterator

import openai

from app.llm.base import LLMError, LLMResponse, Message, StreamChunk, ToolCall, ToolSpec, Usage
from app.llm.cost import cost_usd

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openai": None,  # SDK default
}


def to_openai_tools(tools: list[ToolSpec]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]


class OpenAICompatClient:
    def __init__(
        self,
        provider: str,
        api_key: str,
        default_model: str,
        timeout_s: float = 30.0,
        max_retries: int = 2,
    ):
        self.provider = provider
        self.default_model = default_model
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=BASE_URLS[provider],
            timeout=timeout_s,
            max_retries=max_retries,
        )

    def _usage(self, model: str, u) -> Usage:
        if u is None:
            return Usage()
        return Usage(
            u.prompt_tokens,
            u.completion_tokens,
            cost_usd(model, u.prompt_tokens, u.completion_tokens),
        )

    def _wrap_error(self, e: Exception) -> LLMError:
        # 4xx (except 408/409/429) means *our* request is wrong - retrying or
        # falling back to another provider won't help.
        if (
            isinstance(e, openai.APIStatusError)
            and e.status_code < 500
            and e.status_code
            not in (
                408,
                409,
                429,
            )
        ):
            return LLMError(self.provider, f"{e.status_code}: {e.message}", retryable=False)
        return LLMError(self.provider, f"{type(e).__name__}: {e}", retryable=True)

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        max_tokens: int = 2048,
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        model = model or self.default_model
        kwargs: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as e:
            raise self._wrap_error(e) from e
        latency_ms = (time.perf_counter() - start) * 1000

        choice = resp.choices[0]
        tool_calls = [
            ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}"))
            for tc in (choice.message.tool_calls or [])
        ]
        return LLMResponse(
            text=choice.message.content or "",
            provider=self.provider,
            model=model,
            usage=self._usage(model, resp.usage),
            tool_calls=tool_calls,
            latency_ms=latency_ms,
            stop_reason=choice.finish_reason,
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        max_tokens: int = 2048,
    ) -> AsyncIterator[StreamChunk]:
        model = model or self.default_model
        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                stream=True,
                # Ask the server to send token usage in the final chunk.
                stream_options={"include_usage": True},
            )
            usage = Usage()
            async for chunk in stream:
                if chunk.usage:
                    usage = self._usage(model, chunk.usage)
                if chunk.choices and chunk.choices[0].delta.content:
                    yield StreamChunk(delta=chunk.choices[0].delta.content)
            yield StreamChunk(usage=usage)
        except openai.OpenAIError as e:
            raise self._wrap_error(e) from e
