"""Query rewriting: turn the user's message into better search queries.

Why? Users write questions for humans, not for search engines:
  - follow-ups depend on the chat:   "and for mobile data?"  (mobile data WHAT?)
  - casual words differ from documents: "quit" vs "leave the company"
  - one question can need two lookups: "laptop and internet rules?"

A small, fast LLM rewrites the message into 1-3 standalone search queries
(multi-query). We search with each and fuse the results.

Cost control: uses the FAST model tier and few output tokens. If rewriting
fails for any reason we fall back to the original question - retrieval must
never break because an optional step failed.
"""

import logging

from pydantic import BaseModel, Field

from app.llm.base import LLMClient, Message
from app.llm.structured import complete_structured

log = logging.getLogger(__name__)

REWRITE_PROMPT = """You rewrite user questions into search queries for a company document search engine.

Rules:
- Make each query standalone: resolve "it", "that", "and for X?" using the chat history.
- Use the vocabulary a policy document would use (e.g. "quit" -> "leave the company").
- Return 1 query for a simple question; up to {max_queries} only if it asks about separate topics.
- Keep the important exact terms (names, numbers, codes). No answers, only queries."""


class RewrittenQueries(BaseModel):
    queries: list[str] = Field(
        description="1-3 standalone search queries", min_length=1, max_length=5
    )


async def rewrite_query(
    llm: LLMClient,
    question: str,
    history: list[Message] | None = None,
    max_queries: int = 3,
) -> list[str]:
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in (history or [])[-6:])
    messages: list[Message] = [
        {"role": "system", "content": REWRITE_PROMPT.format(max_queries=max_queries)},
        {
            "role": "user",
            "content": (f"Chat history:\n{convo}\n\n" if convo else "") + f"Question: {question}",
        },
    ]
    try:
        result, _ = await complete_structured(
            llm, messages, RewrittenQueries, max_attempts=2, max_tokens=800
        )
        queries = [q.strip() for q in result.queries if q.strip()][:max_queries]
        return queries or [question]
    except Exception as e:  # noqa: BLE001 - optional step: never fail retrieval because of it
        log.warning("Query rewrite failed, using original question: %s", e)
        return [question]
