"""Adapter for the Anthropic Messages API (Claude).

Same interface as OpenAICompatClient, but the wire format differs:
  - `system` is a top-level parameter, not a message
  - tool calls are `tool_use` content blocks; results are `tool_result` blocks
    inside a *user* message
  - tools use `input_schema` instead of `parameters`
  - no `temperature` / JSON-mode flag on current models: we steer JSON output via
    the prompt and validate it with Pydantic (see structured.py)
Translating between formats is exactly the work a provider abstraction hides.
"""

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from app.llm.base import LLMError, LLMResponse, Message, StreamChunk, ToolCall, ToolSpec, Usage
from app.llm.cost import cost_usd

JSON_INSTRUCTION = "Respond with a single valid JSON object only - no prose, no code fences."


def to_anthropic(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    """Convert OpenAI-format messages to (system, anthropic_messages)."""
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system_parts.append(m["content"])
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m["tool_call_id"],
                "content": m["content"],
            }
            # Parallel tool results must share ONE user message.
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif role == "assistant" and m.get("tool_calls"):
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for tc in m["tool_calls"]:
                fn = tc["function"]
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": fn["name"],
                        "input": json.loads(fn["arguments"] or "{}"),
                    }
                )
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": role, "content": m["content"]})
    return "\n\n".join(system_parts), out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict]:
    return [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in tools
    ]


class AnthropicClient:
    provider = "anthropic"

    def __init__(
        self,
        api_key: str,
        default_model: str = "claude-opus-5-5",
        timeout_s: float = 60.0,
        max_retries: int = 2,
    ):
        self.default_model = default_model
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout_s, max_retries=max_retries
        )

    def _usage(self, model: str, u) -> Usage:
        return Usage(
            u.input_tokens, u.output_tokens, cost_usd(model, u.input_tokens, u.output_tokens)
        )

    def _wrap_error(self, e: Exception) -> LLMError:
        if (
            isinstance(e, anthropic.APIStatusError)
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
        system, msgs = to_anthropic(messages)
        if json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}".strip()
        kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": msgs}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)

        start = time.perf_counter()
        try:
            resp = await self._client.messages.create(**kwargs)
        except anthropic.AnthropicError as e:
            raise self._wrap_error(e) from e
        latency_ms = (time.perf_counter() - start) * 1000

        if resp.stop_reason == "refusal":
            raise LLMError(self.provider, "model refused the request", retryable=False)
        text = "".join(b.text for b in resp.content if b.type == "text")
        tool_calls = [ToolCall(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=model,
            usage=self._usage(model, resp.usage),
            tool_calls=tool_calls,
            latency_ms=latency_ms,
            stop_reason=resp.stop_reason,
        )

    async def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        max_tokens: int = 2048,
    ) -> AsyncIterator[StreamChunk]:
        model = model or self.default_model
        system, msgs = to_anthropic(messages)
        kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": msgs}
        if system:
            kwargs["system"] = system
        try:
            async with self._client.messages.stream(**kwargs) as s:
                async for text in s.text_stream:
                    yield StreamChunk(delta=text)
                final = await s.get_final_message()
            yield StreamChunk(usage=self._usage(model, final.usage))
        except anthropic.AnthropicError as e:
            raise self._wrap_error(e) from e
