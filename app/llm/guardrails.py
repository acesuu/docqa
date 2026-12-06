"""Guardrails: cheap checks before and after the LLM call.

Input guardrails  -> reject requests we shouldn't send (too long, likely injection).
Output guardrails -> catch bad answers before the user sees them (invalid or
                     missing citations = a likely hallucination).

The regex check is a fast first layer: it catches obvious attacks and costs
nothing. It is NOT a complete defence - real systems layer it with a classifier
model (e.g. Llama Prompt Guard), least-privilege tools, and output checks.
"""

import re
from dataclasses import dataclass, field

from app.llm.prompts import NO_ANSWER

MAX_QUESTION_CHARS = 2000

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules|prompts?)",
    r"disregard (the |your )?(system|previous|above)",
    r"you are now (a |an )?(dan|unrestricted|jailbroken|uncensored)\b",  # role hijack
    r"(reveal|print|show|repeat) (me )?(your|the) (system prompt|instructions|hidden prompt)",
    r"\bjailbreak\b",
    r"developer mode",
    r"</?(system|source|sources)>",  # trying to forge our delimiters
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)
_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


def check_input(question: str) -> GuardrailResult:
    reasons = []
    if not question.strip():
        reasons.append("empty question")
    if len(question) > MAX_QUESTION_CHARS:
        reasons.append(f"question longer than {MAX_QUESTION_CHARS} characters")
    if m := _INJECTION_RE.search(question):
        reasons.append(f"possible prompt injection: '{m.group(0)}'")
    return GuardrailResult(allowed=not reasons, reasons=reasons)


@dataclass
class CitationCheck:
    cited: list[int]
    invalid: list[int]  # cited ids that don't exist -> fabricated sources
    is_refusal: bool
    ok: bool


def validate_citations(answer: str, num_sources: int) -> CitationCheck:
    cited = sorted({int(n) for n in _CITATION_RE.findall(answer)})
    invalid = [n for n in cited if not 1 <= n <= num_sources]
    is_refusal = NO_ANSWER.lower().rstrip(".") in answer.lower()
    # A real answer must cite at least one valid source; a refusal needs none.
    ok = not invalid and (is_refusal or bool(cited))
    return CitationCheck(cited=cited, invalid=invalid, is_refusal=is_refusal, ok=ok)
