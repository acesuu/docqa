"""Qdrant: a database built only for vector search.

Compared with pgvector:
  + built for vectors: fast filtered search, quantization, sharding/replication
    for very large collections, a web dashboard (http://localhost:6333/dashboard)
  - one more system to run, back up and secure; no SQL JOINs with your other data

Vocabulary: a "collection" ~ table, a "point" ~ row (id + vector + "payload"),
the payload is the metadata (JSON) we can filter on.
"""

import uuid

import numpy as np
from qdrant_client import AsyncQdrantClient, models

from app.ingestion.chunkers import Chunk
from app.ingestion.pipeline import IngestedDocument
from app.vectorstores.base import DimensionMismatch, SearchFilter, SearchResult, UpsertResult

# Qdrant point ids must be integers or UUIDs. uuid5 turns our chunk_id string
# into the SAME uuid every time, so re-inserting a chunk overwrites it.
_ID_NAMESPACE = uuid.UUID("6f1c8e9a-1d2b-4c3d-9e8f-a1b2c3d4e5f6")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


class QdrantStore:
    name = "qdrant"

    def __init__(
        self, client: AsyncQdrantClient, dim: int, collection: str = "chunks", ef_search: int = 40
    ):
        self._client, self.dim, self.collection, self.ef_search = client, dim, collection, ef_search

    @classmethod
    async def connect(cls, url: str, dim: int, collection: str = "chunks") -> "QdrantStore":
        store = cls(AsyncQdrantClient(url=url, timeout=30), dim, collection)
        await store._create_collection()
        return store

    async def _create_collection(self) -> None:
        if await self._client.collection_exists(self.collection):
            info = await self._client.get_collection(self.collection)
            existing = info.config.params.vectors.size
            if existing != self.dim:
                raise DimensionMismatch(
                    f"Collection '{self.collection}' stores {existing}-d vectors, embedder makes {self.dim}-d."
                )
            return
        await self._client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=64),
        )
        # Payload indexes make filtering on these fields fast.
        for field in ("source_file", "doc_id"):
            await self._client.create_payload_index(
                self.collection, field, field_schema=models.PayloadSchemaType.KEYWORD
            )

    async def upsert_document(self, doc: IngestedDocument) -> UpsertResult:
        result = UpsertResult(doc.doc_id)
        same_version = models.Filter(must=[_match("doc_id", doc.doc_id)])
        if (await self._client.count(self.collection, count_filter=same_version, exact=True)).count:
            result.skipped_duplicate = True
            return result

        old_versions = models.Filter(
            must=[_match("source_file", doc.source_file)],
            must_not=[_match("doc_id", doc.doc_id)],
        )
        old_points, _ = await self._client.scroll(
            self.collection, scroll_filter=old_versions, limit=10_000, with_payload=["doc_id"]
        )
        result.replaced_versions = sorted({p.payload["doc_id"] for p in old_points})
        if old_points:
            await self._client.delete(
                self.collection, points_selector=models.FilterSelector(filter=old_versions)
            )

        await self._client.upsert(
            self.collection,
            points=[
                models.PointStruct(
                    id=_point_id(c.chunk_id),
                    vector=np.asarray(v, dtype=np.float32).tolist(),
                    payload={
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "source_file": c.source_file,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                        "text": c.text,
                        "token_count": c.token_count,
                        "metadata": c.metadata,
                    },
                )
                for c, v in zip(doc.chunks, doc.vectors, strict=True)
            ],
            wait=True,  # return only once the data is searchable
        )
        result.inserted_chunks = len(doc.chunks)
        return result

    async def search(
        self, query_vector: np.ndarray, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchResult]:
        f = filters or SearchFilter()
        must = []
        if f.source_files:
            must.append(
                models.FieldCondition(key="source_file", match=models.MatchAny(any=f.source_files))
            )
        if f.doc_ids:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=f.doc_ids)))
        response = await self._client.query_points(
            self.collection,
            query=np.asarray(query_vector, dtype=np.float32).tolist(),
            limit=k,
            query_filter=models.Filter(must=must) if must else None,
            search_params=models.SearchParams(hnsw_ef=self.ef_search),
            with_payload=True,
        )
        return [
            SearchResult(
                Chunk(
                    text=p.payload["text"],
                    doc_id=p.payload["doc_id"],
                    source_file=p.payload["source_file"],
                    page=p.payload["page"],
                    chunk_index=p.payload["chunk_index"],
                    token_count=p.payload["token_count"],
                    metadata=p.payload.get("metadata", {}),
                ),
                p.score,
            )
            for p in response.points
        ]

    async def delete_document(self, doc_id: str) -> int:
        flt = models.Filter(must=[_match("doc_id", doc_id)])
        n = (await self._client.count(self.collection, count_filter=flt, exact=True)).count
        await self._client.delete(
            self.collection, points_selector=models.FilterSelector(filter=flt), wait=True
        )
        return n

    async def count(self) -> int:
        return (await self._client.count(self.collection, exact=True)).count

    async def drop(self) -> None:
        if await self._client.collection_exists(self.collection):
            await self._client.delete_collection(self.collection)

    async def close(self) -> None:
        await self._client.close()
