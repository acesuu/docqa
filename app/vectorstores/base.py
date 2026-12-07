"""Vector store interface: save chunks + vectors, find the most similar ones.

Same idea as the LLM layer: one interface, several backends (pgvector, Qdrant).
The rest of the app never knows which database is behind it.

Document versions (the "stale data" problem):
  A document is identified by its FILE NAME, a version by its CONTENT HASH (doc_id).
  - Same file, same content   -> skipped (duplicate upload)
  - Same file, NEW content    -> old version's chunks are deleted, new ones added
  So the knowledge base never contains two versions of one file.
"""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from app.ingestion.chunkers import Chunk
from app.ingestion.pipeline import IngestedDocument


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: 1.0 = same direction, 0 = unrelated


@dataclass
class SearchFilter:
    """Metadata filters, applied together with the vector search."""

    source_files: list[str] | None = None
    doc_ids: list[str] | None = None


@dataclass
class UpsertResult:
    doc_id: str
    inserted_chunks: int = 0
    replaced_versions: list[str] = field(default_factory=list)  # old doc_ids that were removed
    skipped_duplicate: bool = False


class DimensionMismatch(RuntimeError):
    """The index was built for a different embedding size than the current model produces."""


class VectorStore(Protocol):
    name: str

    async def upsert_document(self, doc: IngestedDocument) -> UpsertResult: ...

    async def search(
        self, query_vector: np.ndarray, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchResult]: ...

    async def delete_document(self, doc_id: str) -> int: ...

    async def count(self) -> int: ...

    async def close(self) -> None: ...


@runtime_checkable
class KeywordSearchable(Protocol):
    """Stores that can ALSO do keyword (full-text) search, needed for hybrid search.

    pgvector does it with Postgres full-text search. (Qdrant can do the same
    with sparse BM25 vectors - not implemented here.)
    """

    async def keyword_search(
        self, query: str, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchResult]: ...
