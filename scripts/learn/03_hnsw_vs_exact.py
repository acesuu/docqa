"""Experiment: exact search vs HNSW (approximate) search in pgvector.

Exact search compares the question with EVERY vector: always correct, but the
work grows with the number of rows. HNSW walks a graph and only visits a small
part of the data: much faster, but it can MISS some true nearest neighbours.

"Recall@10" = of the true 10 nearest neighbours, how many did HNSW find?
`ef_search` = how much of the graph to explore per query (the speed/recall knob).

    docker compose up -d
    python -m uv run python scripts/learn/03_hnsw_vs_exact.py
"""

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import asyncpg  # noqa: E402
import numpy as np  # noqa: E402
from pgvector.asyncpg import register_vector  # noqa: E402

from app.config import get_settings  # noqa: E402

N, DIM, N_QUERIES, K = 20_000, 384, 100, 10
TABLE = "hnsw_experiment"


def make_data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Clustered vectors, like real embeddings (texts group by topic)."""
    centers = rng.normal(size=(300, DIM))
    data = centers[rng.integers(0, 300, N)] + rng.normal(scale=0.6, size=(N, DIM))
    queries = centers[rng.integers(0, 300, N_QUERIES)] + rng.normal(
        scale=0.6, size=(N_QUERIES, DIM)
    )
    norm = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)  # noqa: E731
    return norm(data), norm(queries)


async def timed_queries(conn, queries, setup_sql: list[str]) -> tuple[list[list[int]], float]:
    results, times = [], []
    for q in queries:
        async with conn.transaction():
            for sql in setup_sql:
                await conn.execute(sql)
            t = time.perf_counter()
            rows = await conn.fetch(
                f"SELECT id FROM {TABLE} ORDER BY embedding <=> $1 LIMIT {K}", q
            )
            times.append((time.perf_counter() - t) * 1000)
        results.append([r["id"] for r in rows])
    return results, statistics.median(times)


def recall(found: list[list[int]], truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth, strict=True)]))


async def main() -> None:
    rng = np.random.default_rng(42)
    data, queries = make_data(rng)

    # Ground truth: exact top-10 with numpy (vectors are normalized -> dot = cosine)
    truth = np.argsort(-(queries @ data.T), axis=1)[:, :K]

    conn = await asyncpg.connect(get_settings().database_url)
    await register_vector(conn)
    try:
        await conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        await conn.execute(f"CREATE TABLE {TABLE} (id int PRIMARY KEY, embedding vector({DIM}))")
        t = time.perf_counter()
        await conn.copy_records_to_table(TABLE, records=[(i, v) for i, v in enumerate(data)])
        print(f"Loaded {N:,} vectors x {DIM} dims in {time.perf_counter() - t:.1f}s")

        exact, exact_ms = await timed_queries(conn, queries, ["SET LOCAL enable_indexscan = off"])
        print(
            f"\nEXACT scan (no index): recall@{K} = {recall(exact, truth):.3f}   median {exact_ms:6.1f} ms/query"
        )

        t = time.perf_counter()
        await conn.execute("SET maintenance_work_mem = '512MB'")
        await conn.execute(
            f"CREATE INDEX ON {TABLE} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
        )
        print(
            f"Built HNSW index in {time.perf_counter() - t:.1f}s  (a one-time cost, paid at insert time)\n"
        )

        print(f"{'ef_search':>10} | {'recall@10':>9} | {'median ms':>9} | speed-up vs exact")
        print("-" * 52)
        for ef in [10, 20, 40, 100, 200]:
            found, ms = await timed_queries(conn, queries, [f"SET LOCAL hnsw.ef_search = {ef}"])
            print(f"{ef:>10} | {recall(found, truth):>9.3f} | {ms:>9.2f} | {exact_ms / ms:>5.1f}x")
    finally:
        await conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
