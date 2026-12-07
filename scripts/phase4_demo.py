"""Phase 4 live demo: compare retrieval strategies with numbers, not opinions.

    docker compose up -d
    python -m uv run python scripts/phase4_demo.py

For each test question we know a phrase that MUST appear in the right chunk.
For each strategy we record the rank of the first chunk containing it:
  hit@1  = right chunk ranked first          (what matters most for the LLM)
  hit@5  = right chunk somewhere in the top 5 (what we actually send)
  MRR    = mean of 1/rank (1.0 = always first, 0.5 = always second, 0 = never found)
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from app.config import get_settings  # noqa: E402
from app.embeddings.fastembed_local import FastEmbedEmbedder  # noqa: E402
from app.ingestion.chunkers import RecursiveChunker  # noqa: E402
from app.ingestion.pipeline import ingest_file  # noqa: E402
from app.llm.factory import get_llm  # noqa: E402
from app.llm.prompts import ContextChunk, build_rag_messages  # noqa: E402
from app.retrieval.rerank import CrossEncoderReranker  # noqa: E402
from app.retrieval.retriever import RetrievalConfig, Retriever  # noqa: E402
from app.vectorstores.pgvector_store import PgVectorStore  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"

# (question, phrase that must be in the right chunk). Mix of paraphrases,
# exact terms, and casual wording that doesn't match the documents' words.
TEST_SET = [
    ("How long until my work computer arrives?", "within 5 working days"),
    ("What happens to my laptop if I quit?", "shipped back within 10 calendar days"),
    ("What's the email for reporting a hack?", "security@northwind.example"),
    ("Who must approve PRs that change the DB schema?", "two approvals"),
    ("How much extra do I earn for being on call?", "150 US dollars"),
    ("Can I keep unused vacation days for next year?", "Up to 5 unused leave days"),
    ("By when must I send my internet bill?", "before the 5th day"),
    ("Do I need a doctor's note when I'm sick?", "doctor's note is required"),
    ("How long does a password have to be?", "at least 14 characters"),
    ("What time is the daily standup?", "10:15 US Eastern Time"),
    ("How long is prod access valid?", "granted for 30 days"),
    ("How much can I spend on courses and books?", "1,000 US dollars"),
    ("Can I build a new service in Go?", "must not be written in other languages"),
    ("How much paid leave do new parents get?", "16 weeks"),
]

STRATEGIES = {
    "vector only": RetrievalConfig(mode="vector", rerank=False),
    "keyword only": RetrievalConfig(mode="keyword", rerank=False),
    "hybrid (RRF)": RetrievalConfig(mode="hybrid", rerank=False),
    "hybrid + rerank": RetrievalConfig(mode="hybrid", rerank=True),
    "hybrid + rerank + rewrite": RetrievalConfig(mode="hybrid", rerank=True, rewrite=True),
}


def header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def short(text: str, n: int = 75) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


async def main() -> None:
    s = get_settings()
    embedder = FastEmbedEmbedder(s.embedding_model)
    store = await PgVectorStore.connect(s.database_url, embedder.dim, table="chunks_small")
    chunker = RecursiveChunker(chunk_size=64, overlap=8)  # small chunks -> harder search
    for path in sorted(SAMPLES.iterdir()):
        await store.upsert_document(ingest_file(path, chunker, embedder))

    t = time.perf_counter()
    reranker = CrossEncoderReranker()
    print(
        f"Index: {await store.count()} small chunks. Reranker loaded in {time.perf_counter() - t:.1f}s"
    )
    retriever = Retriever(store, embedder, reranker, rewrite_llm=get_llm("fast"))

    header("1. SCOREBOARD: which strategy finds the right chunk?")
    ranks: dict[str, list[int | None]] = {}
    latency: dict[str, list[float]] = {}
    for name, cfg in STRATEGIES.items():
        ranks[name], latency[name] = [], []
        for question, phrase in TEST_SET:
            t = time.perf_counter()
            out = await retriever.retrieve(question, cfg)
            latency[name].append((time.perf_counter() - t) * 1000)
            rank = next((i for i, r in enumerate(out.results, 1) if phrase in r.chunk.text), None)
            ranks[name].append(rank)

    print(f"\n  {'strategy':27} {'hit@1':>6} {'hit@5':>6} {'MRR':>6} {'avg ms':>8}")
    print("  " + "-" * 57)
    n = len(TEST_SET)
    for name in STRATEGIES:
        r = ranks[name]
        hit1 = sum(x == 1 for x in r) / n
        hit5 = sum(x is not None for x in r) / n
        mrr = sum(1 / x for x in r if x) / n
        print(f"  {name:27} {hit1:>6.0%} {hit5:>6.0%} {mrr:>6.2f} {sum(latency[name]) / n:>8.0f}")

    header("2. PER QUESTION: rank of the right chunk (- = not in top 5)")
    cols = list(STRATEGIES)
    print("  " + " ".join(f"{c[:9]:>9}" for c in cols) + "   question")
    for i, (q, _) in enumerate(TEST_SET):
        cells = " ".join(f"{(ranks[c][i] or '-'):>9}" for c in cols)
        print(f"  {cells}   {short(q, 45)}")

    header("3. QUERY REWRITING on a follow-up question")
    # "respond" appears in TWO places: code reviews (1 working day) and on-call
    # alerts (15 minutes). Only the chat history says which one is meant.
    history = [
        {"role": "user", "content": "What is the on-call policy?"},
        {
            "role": "assistant",
            "content": "You join the rotation after 3 months; shifts last one week [1].",
        },
    ]
    follow_up = "How fast do I have to respond?"
    right_answer = "within 15 minutes"
    for cfg_name, cfg in [
        ("without rewrite", STRATEGIES["hybrid + rerank"]),
        ("with rewrite", STRATEGIES["hybrid + rerank + rewrite"]),
    ]:
        out = await retriever.retrieve(follow_up, cfg, history=history)
        top = out.results[0].chunk.text
        print(f"\n  [{cfg_name}] searched for: {out.queries}")
        print(f"    top chunk: {short(top, 100)}")
        print(
            f"    top chunk has the on-call answer ('{right_answer}')? {'YES' if right_answer in top else 'NO'}"
        )

    header("4. FULL ANSWER with the best pipeline + where the time goes")
    question = "Can I keep unused vacation days for next year?"
    out = await retriever.retrieve(question, STRATEGIES["hybrid + rerank + rewrite"])
    print(f"  searched for: {out.queries}")
    print(f"  timings (ms): {out.timings_ms}")
    ctx = [ContextChunk(r.chunk.text, r.chunk.source_file, r.chunk.page) for r in out.results]
    answer = await get_llm().complete(build_rag_messages(question, ctx))
    print(f"\n  Q: {question}\n  A: {answer.text}")
    print(f"  (LLM: {answer.latency_ms:.0f} ms)")

    await store.close()


if __name__ == "__main__":
    asyncio.run(main())
