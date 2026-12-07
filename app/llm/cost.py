"""Token counting and cost estimation.

Why track cost even on free tiers? In production every request has a price,
and "what does one answer cost us?" is a question you'll be asked. We compute
the list-price equivalent so the numbers are meaningful when you switch to a
paid tier.

Authoritative token counts come from the API's `usage` field. `estimate_tokens`
is only for *before* a call (e.g. checking a prompt fits the context window).
"""

import tiktoken

# USD per 1M tokens: (input, output). Prices change - verify before quoting.
# Groq: groq.com/pricing. Gemini: ai.google.dev/pricing. Claude: platform.claude.com pricing (2026-10).
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
    "gemini-3.5-flash-lite": (0.10, 0.40),  # estimate - check ai.google.dev/pricing
    "gemini-3.5-flash": (0.30, 2.50),  # estimate
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

TOKENIZER = tiktoken.get_encoding("o200k_base")  # GPT-4o/gpt-oss tokenizer


def estimate_tokens(text: str) -> int:
    """Approximate count. Other model families tokenize differently (+-20%)."""
    return len(TOKENIZER.encode(text))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000
