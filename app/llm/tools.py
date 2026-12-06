"""Tool (function) calling: the model decides to call our Python functions.

The loop:
  1. Send messages + tool schemas.
  2. If the model returns tool calls, run them and append the results as
     `tool` messages (all results of one turn together).
  3. Repeat until the model answers with plain text, or `max_steps` is hit
     (a guard against infinite loops and runaway cost).

Tool arguments come from the model, so treat them as untrusted input:
validate them before acting (here: Pydantic models per tool).
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMClient, LLMResponse, Message, ToolSpec, Usage


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., Awaitable[Any]]

    @property
    def spec(self) -> ToolSpec:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }


async def run_tool_loop(
    llm: LLMClient,
    messages: list[Message],
    tools: list[Tool],
    *,
    max_steps: int = 5,
    max_tokens: int = 2048,
) -> tuple[LLMResponse, list[Message], Usage]:
    by_name = {t.name: t for t in tools}
    convo = list(messages)
    total = Usage()

    for _ in range(max_steps):
        resp = await llm.complete(convo, tools=[t.spec for t in tools], max_tokens=max_tokens)
        total = total + resp.usage
        if not resp.tool_calls:
            return resp, convo, total

        convo.append(
            {
                "role": "assistant",
                "content": resp.text or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in resp.tool_calls
                ],
            }
        )
        for tc in resp.tool_calls:
            convo.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": await _execute(by_name, tc.name, tc.arguments),
                }
            )

    raise RuntimeError(f"Tool loop did not finish within {max_steps} steps")


async def _execute(by_name: dict[str, Tool], name: str, arguments: dict) -> str:
    """Run one tool. Errors are returned to the model as text so it can recover."""
    tool = by_name.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'"
    try:
        args = tool.args_model.model_validate(arguments)
    except ValidationError as e:
        return f"Error: invalid arguments: {e}"
    try:
        result = await tool.fn(**args.model_dump())
    except Exception as e:  # noqa: BLE001 - surface any tool failure to the model
        return f"Error: tool failed: {e}"
    return result if isinstance(result, str) else json.dumps(result)
