"""Provider-neutral LLM interface.

Every provider adapter (OpenAI-compatible, Anthropic, ...) returns these same
types, so the rest of the app never imports a vendor SDK directly. Swapping
providers is a config change, not a code change.

Messages use the OpenAI chat format (the de-facto standard):
    {"role": "system" | "user" | "assistant" | "tool", "content": "..."}
Adapters for other APIs translate to their native format.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

Message = dict[str, Any]
ToolSpec = dict[str, Any]  # {"name", "description", "parameters": <JSON schema>}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0  # includes hidden reasoning tokens on reasoning models
    cost_usd: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: Usage = field(default_factory=Usage)
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    stop_reason: str | None = None


@dataclass
class StreamChunk:
    """One streamed event: either a text delta, or the final usage summary."""

    delta: str = ""
    usage: Usage | None = None  # set only on the last chunk


class LLMError(Exception):
    """Raised by adapters after the SDK's own retries are exhausted."""

    def __init__(self, provider: str, message: str, retryable: bool = True):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.retryable = retryable


class LLMClient(Protocol):
    provider: str
    default_model: str

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        max_tokens: int = 2048,
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse: ...

    def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        max_tokens: int = 2048,
    ) -> AsyncIterator[StreamChunk]: ...
