"""The Retriever: runs the whole "find the best chunks" pipeline.

    question
      -> (optional) rewrite into 1-3 search queries      [fast LLM]
      -> for each query, IN PARALLEL:
           vector search  (meaning)                      [embedder + HNSW]
           keyword search (exact words)                  [Postgres full-text]
      -> merge all lists with Reciprocal Rank Fusion      [hybrid.py]
      -> keep ~20 candidates
      -> (optional) rerank them with a cross-encoder      [rerank.py]
      -> top 5 go to the LLM

Every step can be switched on/off with RetrievalConfig. That lets us MEASURE
each step's value (Phase 7) instead of guessing.

Note on async: embedding and reranking run on the CPU and would block the
event loop (no other request could be served meanwhile), so we run them in a
worker thread with asyncio.to_thread.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Literal

from app.embeddings.base import Embedder
from app.llm.base import LLMClient, Message
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.query_rewrite import rewrite_query
from app.retrieval.rerank import CrossEncoderReranker
from app.vectorstores.base import KeywordSearchable, SearchFilter, SearchResult, VectorStore


@dataclass
class RetrievalConfig:
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    rerank: bool = True
    rewrite: bool = False
    candidates: int = 20  # how many to fetch per search before fusing/reranking
    top_k: int = 5  # how many chunks finally go to the LLM
    max_queries: int = 3


@dataclass
class RetrievalResult:
    results: list[SearchResult]
    queries: list[str]  # what was actually searched for
    timings_ms: dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: CrossEncoderReranker | None = None,
        rewrite_llm: LLMClient | None = None,
    ):
        self.store, self.embedder, self.reranker, self.rewrite_llm = (
            store,
            embedder,
            reranker,
            rewrite_llm,
        )

    async def retrieve(
        self,
        question: str,
        config: RetrievalConfig | None = None,
        filters: SearchFilter | None = None,
        history: list[Message] | None = None,
    ) -> RetrievalResult:
        cfg = config or RetrievalConfig()
        timings: dict[str, float] = {}
        t = time.perf_counter()

        # 1. Query rewriting
        queries = [question]
        if cfg.rewrite and self.rewrite_llm:
            queries = await rewrite_query(self.rewrite_llm, question, history, cfg.max_queries)
            timings["rewrite"] = _ms(t)
            t = time.perf_counter()

        # 2. Search every query with every enabled method, concurrently
        searches = []
        for q in queries:
            if cfg.mode in ("vector", "hybrid"):
                searches.append(self._vector_search(q, cfg.candidates, filters))
            if cfg.mode in ("keyword", "hybrid"):
                searches.append(self._keyword_search(q, cfg.candidates, filters))
        result_lists = await asyncio.gather(*searches)
        timings["search"] = _ms(t)
        t = time.perf_counter()

        # 3. Fuse (only needed when there is more than one list)
        fused = result_lists[0] if len(result_lists) == 1 else reciprocal_rank_fusion(result_lists)
        candidates = fused[: cfg.candidates]

        # 4. Rerank. For a follow-up ("and for mobile data?") the raw question is
        #    meaningless on its own, so we rerank against the rewritten queries.
        if cfg.rerank and self.reranker and candidates:
            rerank_query = " ".join(queries) if history else question
            results = await asyncio.to_thread(
                self.reranker.rerank, rerank_query, candidates, cfg.top_k
            )
            timings["rerank"] = _ms(t)
        else:
            results = candidates[: cfg.top_k]

        return RetrievalResult(results, queries, timings)

    async def _vector_search(
        self, query: str, k: int, filters: SearchFilter | None
    ) -> list[SearchResult]:
        vector = await asyncio.to_thread(self.embedder.embed_query, query)
        return await self.store.search(vector, k=k, filters=filters)

    async def _keyword_search(
        self, query: str, k: int, filters: SearchFilter | None
    ) -> list[SearchResult]:
        if not isinstance(self.store, KeywordSearchable):
            raise TypeError(f"{self.store.name} does not support keyword search; use mode='vector'")
        return await self.store.keyword_search(query, k=k, filters=filters)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
