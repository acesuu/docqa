"""Phase 4 tests: RRF math, retriever orchestration (with fakes), query rewriting,
and keyword search against real Postgres (integration, skipped if not running)."""

import uuid

import numpy as np
import pytest

from app.config import get_settings
from app.embeddings.base import normalize
from app.ingestion.chunkers import Chunk
from app.ingestion.pipeline import IngestedDocument
from app.llm.base import LLMError
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.query_rewrite import rewrite_query
from app.retrieval.retriever import RetrievalConfig, Retriever
from app.vectorstores.base import SearchResult
from app.vectorstores.pgvector_store import PgVectorStore
from tests.test_llm import FakeLLM


def chunk(cid: str, text: str = "") -> Chunk:
    return Chunk(
        text=text or cid,
        doc_id="d",
        source_file="f.md",
        page=None,
        chunk_index=int(cid[1:]),
        token_count=1,
    )


def results(*ids: str) -> list[SearchResult]:
    return [SearchResult(chunk(i), 1.0) for i in ids]


def ids(rs: list[SearchResult]) -> list[str]:
    return [r.chunk.chunk_id for r in rs]


# ------------------------------------------------------------------ RRF
def test_rrf_rewards_agreement():
    vector = results("c1", "c2", "c3")
    keyword = results("c3", "c4", "c1")
    fused = reciprocal_rank_fusion([vector, keyword])
    # c1 (ranks 1+3) and c3 (ranks 3+1) appear in both lists -> top two
    assert set(ids(fused)[:2]) == {"d-1", "d-3"}
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63)


def test_rrf_single_list_keeps_order():
    assert ids(reciprocal_rank_fusion([results("c3", "c1", "c2")])) == ["d-3", "d-1", "d-2"]


def test_rrf_item_in_one_list_still_counts():
    fused = reciprocal_rank_fusion([results("c1"), results("c2")])
    assert set(ids(fused)) == {"d-1", "d-2"}


# ------------------------------------------------------------------ retriever with fakes
class FakeStore:
    name = "fake"

    def __init__(self):
        self.vector_calls, self.keyword_calls = 0, []

    async def search(self, query_vector, k=5, filters=None):
        self.vector_calls += 1
        return results("c1", "c2", "c3")[:k]

    async def keyword_search(self, query, k=5, filters=None):
        self.keyword_calls.append(query)
        return results("c3", "c4")[:k]


class VectorOnlyStore:
    name = "vector-only"

    async def search(self, query_vector, k=5, filters=None):
        return results("c1")


class FakeEmbedder:
    name, dim = "fake", 2

    def embed_query(self, text):
        return normalize(np.array([1.0, 0.0]))


class ReverseReranker:
    """Puts the candidates in reverse order - easy to detect in a test."""

    def rerank(self, query, candidates, top_k=5):
        self.query = query
        return [SearchResult(r.chunk, float(i)) for i, r in enumerate(reversed(candidates))][:top_k]


async def test_vector_mode_uses_only_vector_search():
    store = FakeStore()
    out = await Retriever(store, FakeEmbedder()).retrieve(
        "q", RetrievalConfig(mode="vector", rerank=False)
    )
    assert store.vector_calls == 1 and store.keyword_calls == []
    assert ids(out.results) == ["d-1", "d-2", "d-3"]


async def test_hybrid_mode_fuses_both():
    store = FakeStore()
    out = await Retriever(store, FakeEmbedder()).retrieve(
        "q", RetrievalConfig(mode="hybrid", rerank=False)
    )
    assert store.vector_calls == 1 and store.keyword_calls == ["q"]
    assert ids(out.results)[0] == "d-3"  # c3 is in BOTH lists
    assert "d-4" in ids(out.results)  # keyword-only result still included


async def test_rerank_reorders_and_cuts_to_top_k():
    reranker = ReverseReranker()
    out = await Retriever(FakeStore(), FakeEmbedder(), reranker).retrieve(
        "my question", RetrievalConfig(mode="vector", top_k=2)
    )
    assert ids(out.results) == ["d-3", "d-2"]
    assert reranker.query == "my question"
    assert "rerank" in out.timings_ms


async def test_keyword_mode_needs_keyword_capable_store():
    with pytest.raises(TypeError):
        await Retriever(VectorOnlyStore(), FakeEmbedder()).retrieve(
            "q", RetrievalConfig(mode="keyword")
        )


async def test_rewrite_searches_every_query():
    llm = FakeLLM(['{"queries": ["laptop return policy", "internet reimbursement"]}'])
    store = FakeStore()
    out = await Retriever(store, FakeEmbedder(), rewrite_llm=llm).retrieve(
        "laptop and internet rules?", RetrievalConfig(mode="hybrid", rerank=False, rewrite=True)
    )
    assert out.queries == ["laptop return policy", "internet reimbursement"]
    assert store.vector_calls == 2
    assert store.keyword_calls == ["laptop return policy", "internet reimbursement"]


async def test_followup_reranks_with_rewritten_query():
    llm = FakeLLM(['{"queries": ["mobile data plan reimbursement"]}'])
    reranker = ReverseReranker()
    history = [
        {"role": "user", "content": "internet reimbursement?"},
        {"role": "assistant", "content": "$40"},
    ]
    await Retriever(FakeStore(), FakeEmbedder(), reranker, llm).retrieve(
        "and for mobile data?", RetrievalConfig(rewrite=True), history=history
    )
    assert reranker.query == "mobile data plan reimbursement"


# ------------------------------------------------------------------ query rewrite
async def test_rewrite_falls_back_to_original_on_error():
    llm = FakeLLM(error=LLMError("groq", "down"))
    assert await rewrite_query(llm, "What is the leave policy?") == ["What is the leave policy?"]


async def test_rewrite_includes_history_in_prompt():
    llm = FakeLLM(['{"queries": ["mobile data reimbursement"]}'])
    history = [{"role": "user", "content": "How much internet money?"}]
    await rewrite_query(llm, "and mobile data?", history)
    assert "How much internet money?" in llm.calls[0][-1]["content"]


# ------------------------------------------------------------------ keyword search (Postgres)
@pytest.fixture
async def pg_store():
    try:
        store = await PgVectorStore.connect(
            get_settings().database_url, 2, table=f"test_{uuid.uuid4().hex[:8]}"
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Postgres not reachable ({type(e).__name__})")
    texts = [
        "Company laptops must be returned within 10 days.",
        "Report security incidents to security@northwind.example within 1 hour.",
        "Annual leave is 22 days per year.",
    ]
    chunks = [Chunk(t, "doc", "h.pdf", 1, i, 5) for i, t in enumerate(texts)]
    await store.upsert_document(
        IngestedDocument("doc", "h.pdf", chunks, normalize(np.ones((3, 2))))
    )
    yield store
    await store.drop()
    await store.close()


@pytest.mark.integration
async def test_keyword_search_matches_word_stems(pg_store):
    hits = await pg_store.keyword_search(
        "When do I return my laptop?"
    )  # "laptop" ~ "laptops", "return" ~ "returned"
    assert hits[0].chunk.text.startswith("Company laptops")


@pytest.mark.integration
async def test_keyword_search_uses_or_not_and(pg_store):
    # "holiday" appears nowhere, but "leave" does -> still a hit
    hits = await pg_store.keyword_search("holiday leave")
    assert [h.chunk.text for h in hits] == ["Annual leave is 22 days per year."]


@pytest.mark.integration
async def test_keyword_search_exact_email(pg_store):
    hits = await pg_store.keyword_search("security@northwind.example")
    assert "security@northwind.example" in hits[0].chunk.text
