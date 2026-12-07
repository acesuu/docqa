"""Phase 3 live demo: store chunks in pgvector + Qdrant, search, filter, version.

docker compose up -d
python -m uv run python scripts/phase3_demo.py
"""

import asyncio
import re
import shutil
import sys
import tempfile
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
from app.vectorstores.base import SearchFilter  # noqa: E402
from app.vectorstores.pgvector_store import PgVectorStore  # noqa: E402
from app.vectorstores.qdrant_store import QdrantStore  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def label(c) -> str:
    return c.source_file + (f" p{c.page}" if c.page else "")


def short(text: str, n: int = 80) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= n else text[: n - 3] + "..."


async def main() -> None:
    s = get_settings()
    embedder = FastEmbedEmbedder(s.embedding_model)
    chunker = RecursiveChunker(chunk_size=128, overlap=16)
    pg = await PgVectorStore.connect(s.database_url, embedder.dim)
    qd = await QdrantStore.connect(s.qdrant_url, embedder.dim)
    stores = [pg, qd]

    header("1. INGEST: file -> chunks -> vectors -> database")
    for path in sorted(SAMPLES.iterdir()):
        doc = ingest_file(path, chunker, embedder)
        for store in stores:
            t = time.perf_counter()
            r = await store.upsert_document(doc)
            status = (
                "skipped (already stored)"
                if r.skipped_duplicate
                else f"inserted {r.inserted_chunks} chunks"
            )
            print(
                f"  {store.name:8} {path.name:30} {status:26} {(time.perf_counter() - t) * 1000:5.0f} ms"
            )
    for store in stores:
        print(f"  {store.name}: {await store.count()} chunks stored")
    print("\n  -> Run this script again: everything is 'skipped', because the data SURVIVED.")

    header("2. SEARCH both databases with the same question")
    question = "What happens to my laptop if I quit?"
    q_vec = embedder.embed_query(question)
    print(f"  Q: {question}")
    for store in stores:
        t = time.perf_counter()
        results = await store.search(q_vec, k=3)
        ms = (time.perf_counter() - t) * 1000
        print(f"\n  [{store.name}] {ms:.1f} ms")
        for r in results:
            print(f"    {r.score:.3f}  [{label(r.chunk)}] {short(r.chunk.text)}")

    header("3. METADATA FILTER: search only inside one file")
    flt = SearchFilter(source_files=["engineering_faq.md"])
    for r in await pg.search(
        embedder.embed_query("How do I get access to servers?"), k=2, filters=flt
    ):
        print(f"    {r.score:.3f}  [{label(r.chunk)}] {short(r.chunk.text)}")

    header("4. Is Postgres really using the HNSW index?")
    async with pg._pool.acquire() as conn, conn.transaction():
        # With only ~11 rows, scanning everything is cheaper, so Postgres would skip
        # the index. We discourage that here just to SEE the index plan.
        await conn.execute("SET LOCAL enable_seqscan = off")
        plan = await conn.fetch(
            "EXPLAIN SELECT chunk_id FROM chunks ORDER BY embedding <=> $1 LIMIT 3", q_vec
        )
    for row in plan:
        print("   ", short(row[0], 100))  # the query vector itself is 384 numbers - cut it

    header("5. STALE DATA: upload a NEW version of the same file")
    with tempfile.TemporaryDirectory() as tmp:
        updated = Path(tmp) / "policy_updates_2026-11.txt"
        shutil.copy(SAMPLES / updated.name, updated)
        updated.write_text(
            updated.read_text(encoding="utf-8").replace("Lisbon, Portugal", "Porto, Portugal"),
            encoding="utf-8",
        )
        new_doc = ingest_file(updated, chunker, embedder)
        r = await pg.upsert_document(new_doc)
        print(
            f"  uploaded edited file -> removed old version(s) {r.replaced_versions}, inserted {r.inserted_chunks}"
        )
        hit = (await pg.search(embedder.embed_query("Where is the company retreat?"), k=1))[0]
        retreat = next(x for x in re.split(r"(?<=\.)\s+", hit.chunk.text) if "retreat" in x)
        print(f'  search now finds: "{retreat}"')
        if "Porto" in hit.chunk.text:
            print("  -> only the NEW version is searchable")
    original = ingest_file(SAMPLES / "policy_updates_2026-11.txt", chunker, embedder)
    await pg.upsert_document(original)  # put the real file back
    print("  (restored the original file)")

    header("6. FULL RAG, now reading from the database")
    llm = get_llm()
    hits = await pg.search(q_vec, k=4)
    ctx = [ContextChunk(h.chunk.text, h.chunk.source_file, h.chunk.page) for h in hits]
    answer = await llm.complete(build_rag_messages(question, ctx))
    print(f"  Q: {question}\n  A: {answer.text}")

    for store in stores:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
