"""Structured output: get a validated Pydantic object back from an LLM.

Strategy (works on every provider):
  1. Put the JSON schema of the target model in the system prompt.
  2. Ask for JSON (JSON mode where the provider supports it).
  3. Validate with Pydantic.
  4. On failure, send the validation error back and ask the model to fix it
     ("self-correction"), up to `max_attempts`.

Some providers also offer *constrained decoding* (OpenAI `json_schema` strict
mode, Anthropic `output_config.format`) that guarantees schema-valid output.
Validate-and-retry is the portable fallback and still needed for semantic checks.
"""

import json

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMClient, Message, Usage


class StructuredOutputError(Exception):
    pass


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


async def complete_structured[T: BaseModel](
    llm: LLMClient,
    messages: list[Message],
    schema: type[T],
    *,
    max_attempts: int = 3,
    max_tokens: int = 2048,
) -> tuple[T, Usage]:
    schema_json = json.dumps(schema.model_json_schema())
    instruction = (
        "Return ONLY a JSON object that conforms to this JSON schema "
        f"(no markdown, no extra keys):\n{schema_json}"
    )
    convo: list[Message] = [{"role": "system", "content": instruction}, *messages]
    total = Usage()

    for _ in range(max_attempts):
        resp = await llm.complete(convo, json_mode=True, max_tokens=max_tokens)
        total = total + resp.usage
        try:
            return schema.model_validate_json(_strip_fences(resp.text)), total
        except ValidationError as e:
            convo += [
                {"role": "assistant", "content": resp.text},
                {
                    "role": "user",
                    "content": f"That JSON was invalid:\n{e}\nReturn the corrected JSON object only.",
                },
            ]
    raise StructuredOutputError(f"No valid {schema.__name__} after {max_attempts} attempts")
