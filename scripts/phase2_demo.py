"""Phase 2 live demo: load -> chunk -> embed -> search -> answer.

    python -m uv run python scripts/phase2_demo.py

(The first run downloads the bge-small model, ~130 MB.)
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.embeddings.base import cosine_similarity  # noqa: E402
from app.embeddings.fastembed_local import FastEmbedEmbedder  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402
from app.ingestion.chunkers import (  # noqa: E402
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
    chunk_document,
)
from app.ingestion.loaders import load_file  # noqa: E402
from app.ingestion.pipeline import ingest_file  # noqa: E402
from app.llm.factory import get_llm  # noqa: E402
from app.llm.guardrails import validate_citations  # noqa: E402
from app.llm.prompts import ContextChunk, build_rag_messages  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def label(c) -> str:
    return c.source_file + (f" p{c.page}" if c.page else "")


def short(text: str, n: int = 110) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= n else text[: n - 3] + "..."


async def main() -> None:
    header("1. LOAD: every file becomes clean text + metadata")
    docs = [load_file(p) for p in sorted(SAMPLES.iterdir())]
    for d in docs:
        print(f"  {d.source_file:30} {d.file_type:4} pages={len(d.pages)}  doc_id={d.doc_id}")

    header("2. EMBED: text -> vector (what does a vector look like?)")
    t = time.perf_counter()
    embedder = FastEmbedEmbedder()
    print(
        f"  model={embedder.name}  dim={embedder.dim}  (loaded in {time.perf_counter() - t:.1f}s)"
    )
    v = embedder.embed_query("laptop")
    print(
        f"  'laptop' -> [{', '.join(f'{x:.3f}' for x in v[:6])}, ... {embedder.dim - 6} more numbers]"
    )
    words = ["computer", "notebook PC", "holiday", "banana"]
    sims = cosine_similarity(v, embedder.embed_documents(words))
    for w, s in sorted(zip(words, sims, strict=True), key=lambda x: -x[1]):
        print(f"  similarity('laptop', {w!r:14}) = {s:.3f}")

    header("3. CHUNK: three strategies on the handbook PDF")
    handbook = next(d for d in docs if d.file_type == "pdf")
    chunkers = [
        FixedSizeChunker(chunk_size=64, overlap=8),
        RecursiveChunker(chunk_size=64, overlap=8),
        SemanticChunker(embedder.embed_documents, max_chunk_size=128),
    ]
    for ch in chunkers:
        chunks = chunk_document(handbook, ch)
        sizes = [c.token_count for c in chunks]
        print(
            f"\n  [{ch.name}] {len(chunks)} chunks, tokens min/avg/max = "
            f"{min(sizes)}/{np.mean(sizes):.0f}/{max(sizes)}"
        )
        for c in chunks[4:6]:
            print(f'    page {c.page}: "{short(c.text)}"')

    header("4. SEARCH: the question that failed in Phase 1")
    chunker = RecursiveChunker(chunk_size=128, overlap=16)
    ingested = [ingest_file(p, chunker, embedder) for p in sorted(SAMPLES.iterdir())]
    all_chunks = [c for d in ingested for c in d.chunks]
    all_vectors = np.vstack([d.vectors for d in ingested])
    print(f"  index: {len(all_chunks)} chunks x {all_vectors.shape[1]} dims")

    def search(question: str, k: int = 3):
        scores = cosine_similarity(embedder.embed_query(question), all_vectors)
        top = np.argsort(-scores)[:k]
        return [(all_chunks[i], float(scores[i])) for i in top]

    question = "What happens to my laptop if I quit?"
    keyword_hits = [
        c
        for c in all_chunks
        if {"laptop", "quit"} <= {w.strip(".,").lower() for w in c.text.split()}
    ]
    print(f"\n  Q: {question}")
    print(
        f"  keyword search (needs 'laptop' AND 'quit'): {len(keyword_hits)} hits  <- Phase 1 problem"
    )
    print("  embedding search:")
    for c, s in search(question):
        print(f"    {s:.3f}  [{label(c)}] {short(c.text, 90)}")

    header("5. Same search with Gemini embeddings (768-d, hosted)")
    s = get_settings()
    gem = GeminiEmbedder(s.gemini_api_key)
    t = time.perf_counter()
    gem_vectors = gem.embed_documents([c.text for c in all_chunks])
    print(
        f"  embedded {len(all_chunks)} chunks in {time.perf_counter() - t:.1f}s via API, dim={gem.dim}"
    )
    scores = cosine_similarity(gem.embed_query(question), gem_vectors)
    for i in np.argsort(-scores)[:3]:
        print(f"    {scores[i]:.3f}  [{label(all_chunks[i])}] {short(all_chunks[i].text, 90)}")

    header("6. FULL RAG: retrieve top chunks -> LLM answers with citations")
    llm = get_llm()
    for q in [
        question,
        "How much internet reimbursement can I claim?",
        "Do we get stock options?",
    ]:
        hits = search(q, k=4)
        ctx = [ContextChunk(c.text, c.source_file, c.page) for c, _ in hits]
        r = await llm.complete(build_rag_messages(q, ctx))
        print(f"\n  Q: {q}\n  A: {r.text}")
        print(f"     sources: {[label(c) for c, _ in hits]}")
        print(
            f"     citations ok={validate_citations(r.text, len(ctx)).ok}  ({r.latency_ms:.0f} ms)"
        )


if __name__ == "__main__":
    asyncio.run(main())
