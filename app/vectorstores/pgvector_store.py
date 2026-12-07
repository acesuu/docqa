"""Postgres + pgvector: vectors stored in an ordinary SQL table.

Why pgvector? Most companies already run Postgres. Vectors then live next to
the rest of the data: one backup, one access-control system, and normal SQL
(JOINs, WHERE filters, transactions) works on them.

Key ideas in this file:
  - `vector(384)` column: the dimension is FIXED by the schema.
  - `<=>` operator = cosine DISTANCE (0 = identical). similarity = 1 - distance.
    Others: `<#>` negative inner product, `<->` Euclidean (L2) distance.
    Our vectors are normalized, so cosine and inner product rank identically.
  - HNSW index: an approximate-nearest-neighbour graph. Without it Postgres
    compares the query with EVERY row (exact, but slow on millions of rows).
      m               = links per node (more = better recall, more memory)
      ef_construction = effort while building (more = better graph, slower build)
      ef_search       = effort per query  (more = better recall, slower query)
  - `tsv` column: a full-text (keyword) index, used for hybrid search in Phase 4.
"""

import json

import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector

from app.ingestion.chunkers import Chunk
from app.ingestion.pipeline import IngestedDocument
from app.vectorstores.base import DimensionMismatch, SearchFilter, SearchResult, UpsertResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS {table} (
    chunk_id     text PRIMARY KEY,
    doc_id       text NOT NULL,
    source_file  text NOT NULL,
    page         int,
    chunk_index  int NOT NULL,
    text         text NOT NULL,
    token_count  int NOT NULL,
    metadata     jsonb NOT NULL DEFAULT '{{}}',
    embedding    vector({dim}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS {table}_embedding_hnsw ON {table}
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS {table}_tsv_gin ON {table} USING gin (tsv);
CREATE INDEX IF NOT EXISTS {table}_doc_id ON {table} (doc_id);
CREATE INDEX IF NOT EXISTS {table}_source_file ON {table} (source_file);
"""

_COLUMNS = "chunk_id, doc_id, source_file, page, chunk_index, text, token_count, metadata"


def _row_to_chunk(row: asyncpg.Record) -> Chunk:
    return Chunk(
        text=row["text"],
        doc_id=row["doc_id"],
        source_file=row["source_file"],
        page=row["page"],
        chunk_index=row["chunk_index"],
        token_count=row["token_count"],
        metadata=json.loads(row["metadata"]),
    )


class PgVectorStore:
    name = "pgvector"

    def __init__(self, pool: asyncpg.Pool, dim: int, table: str = "chunks", ef_search: int = 40):
        self._pool, self.dim, self.table, self.ef_search = pool, dim, table, ef_search

    @classmethod
    async def connect(cls, dsn: str, dim: int, table: str = "chunks") -> "PgVectorStore":
        # The extension must exist before the pool registers the `vector` type.
        conn = await asyncpg.connect(dsn)
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        finally:
            await conn.close()
        # A connection POOL keeps connections open and reuses them - opening a
        # new database connection per request is slow (~10-50 ms each).
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=10, init=register_vector)
        store = cls(pool, dim, table)
        await store._create_schema()
        return store

    async def _create_schema(self) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(SCHEMA.format(table=self.table, dim=self.dim))
            # For a vector column, atttypmod stores its dimension.
            existing = await conn.fetchval(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = $1::regclass AND attname = 'embedding'",
                self.table,
            )
        if existing != self.dim:
            raise DimensionMismatch(
                f"Table '{self.table}' stores {existing}-d vectors but the embedder makes "
                f"{self.dim}-d vectors. Use a new table or re-ingest all documents."
            )

    async def upsert_document(self, doc: IngestedDocument) -> UpsertResult:
        result = UpsertResult(doc.doc_id)
        async with self._pool.acquire() as conn, conn.transaction():
            # A transaction = all-or-nothing: if inserting fails halfway, the
            # old version is NOT deleted and nobody sees a half-loaded document.
            if await conn.fetchval(
                f"SELECT 1 FROM {self.table} WHERE doc_id = $1 LIMIT 1", doc.doc_id
            ):
                result.skipped_duplicate = True
                return result
            old = await conn.fetch(
                f"DELETE FROM {self.table} WHERE source_file = $1 AND doc_id <> $2 RETURNING doc_id",
                doc.source_file,
                doc.doc_id,
            )
            result.replaced_versions = sorted({r["doc_id"] for r in old})
            await conn.executemany(
                f"INSERT INTO {self.table} ({_COLUMNS}, embedding) "
                "VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)",
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.source_file,
                        c.page,
                        c.chunk_index,
                        c.text,
                        c.token_count,
                        json.dumps(c.metadata),
                        np.asarray(v, dtype=np.float32),
                    )
                    for c, v in zip(doc.chunks, doc.vectors, strict=True)
                ],
            )
            result.inserted_chunks = len(doc.chunks)
        return result

    async def search(
        self, query_vector: np.ndarray, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchResult]:
        f = filters or SearchFilter()
        sql = f"""
            SELECT {_COLUMNS}, 1 - (embedding <=> $1) AS score
            FROM {self.table}
            WHERE ($2::text[] IS NULL OR source_file = ANY($2))
              AND ($3::text[] IS NULL OR doc_id = ANY($3))
            ORDER BY embedding <=> $1
            LIMIT $4
        """
        async with self._pool.acquire() as conn, conn.transaction():
            # SET LOCAL only lasts for this transaction, so it can't leak to other requests.
            await conn.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}")
            # With a WHERE filter, HNSW may find fewer than k matching rows.
            # pgvector >= 0.8 "iterative scan" keeps searching until it has k.
            await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = await conn.fetch(
                sql, np.asarray(query_vector, dtype=np.float32), f.source_files, f.doc_ids, k
            )
        return [SearchResult(_row_to_chunk(r), float(r["score"])) for r in rows]

    async def keyword_search(
        self, query: str, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchResult]:
        """Full-text search on the `tsv` column (exact words, after stemming).

        Postgres turns text into "lexemes": lower-case word stems without stop
        words ("Laptops are returned" -> 'laptop', 'return'). We then match
        query lexemes against the GIN index.

        plainto_tsquery joins words with AND (&) - every word must appear, which
        is too strict for natural questions. We swap & for OR (|), and let the
        ranking (ts_rank_cd: how often + how close together the words appear)
        put chunks matching MORE words first. Similar in spirit to BM25.
        """
        f = filters or SearchFilter()
        sql = f"""
            WITH q AS (
                SELECT replace(plainto_tsquery('english', $1)::text, '&', '|')::tsquery AS query
            )
            SELECT {_COLUMNS}, ts_rank_cd(tsv, q.query) AS score
            FROM {self.table}, q
            WHERE tsv @@ q.query
              AND ($2::text[] IS NULL OR source_file = ANY($2))
              AND ($3::text[] IS NULL OR doc_id = ANY($3))
            ORDER BY score DESC
            LIMIT $4
        """
        rows = await self._pool.fetch(sql, query, f.source_files, f.doc_ids, k)
        return [SearchResult(_row_to_chunk(r), float(r["score"])) for r in rows]

    async def delete_document(self, doc_id: str) -> int:
        status = await self._pool.execute(f"DELETE FROM {self.table} WHERE doc_id = $1", doc_id)
        return int(status.split()[-1])  # "DELETE 7" -> 7

    async def count(self) -> int:
        return await self._pool.fetchval(f"SELECT count(*) FROM {self.table}")

    async def drop(self) -> None:
        """Delete the whole table (used by tests and demos)."""
        await self._pool.execute(f"DROP TABLE IF EXISTS {self.table}")

    async def close(self) -> None:
        await self._pool.close()
