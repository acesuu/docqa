"""Phase 3 integration tests: run the SAME tests against pgvector and Qdrant.

They need the databases running (`docker compose up -d`) and are skipped
otherwise. Each test uses its own temporary table/collection and drops it.

Vectors are 3-d and hand-made, so we know exactly what should rank first:
  x-axis = "laptops", y-axis = "holidays", z-axis = "security".
"""

import uuid

import numpy as np
import pytest

from app.config import get_settings
from app.embeddings.base import normalize
from app.ingestion.chunkers import Chunk
from app.ingestion.pipeline import IngestedDocument
from app.vectorstores.base import DimensionMismatch, SearchFilter
from app.vectorstores.pgvector_store import PgVectorStore
from app.vectorstores.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration
DIM = 3


def make_doc(
    source_file: str, version: str, texts_and_vectors: list[tuple[str, list[float]]]
) -> IngestedDocument:
    doc_id = f"{source_file}-{version}"
    chunks = [
        Chunk(text=t, doc_id=doc_id, source_file=source_file, page=1, chunk_index=i, token_count=5)
        for i, (t, _) in enumerate(texts_and_vectors)
    ]
    vectors = normalize(np.array([v for _, v in texts_and_vectors], dtype=np.float32))
    return IngestedDocument(doc_id, source_file, chunks, vectors)


HANDBOOK = make_doc(
    "handbook.pdf",
    "v1",
    [
        ("Return the laptop within 10 days.", [1.0, 0.1, 0.0]),
        ("You get 22 days of annual leave.", [0.0, 1.0, 0.1]),
        ("Use two-factor authentication.", [0.1, 0.0, 1.0]),
    ],
)
FAQ = make_doc("faq.md", "v1", [("Laptops are MacBook or ThinkPad.", [0.9, 0.0, 0.2])])


async def _pg(dim=DIM, table=None):
    return await PgVectorStore.connect(
        get_settings().database_url, dim, table=table or f"test_{uuid.uuid4().hex[:8]}"
    )


async def _qd(dim=DIM, collection=None):
    return await QdrantStore.connect(
        get_settings().qdrant_url, dim, collection=collection or f"test_{uuid.uuid4().hex[:8]}"
    )


@pytest.fixture(params=["pgvector", "qdrant"])
async def store(request):
    try:
        s = await (_pg() if request.param == "pgvector" else _qd())
    except Exception as e:  # noqa: BLE001
        pytest.skip(
            f"{request.param} not reachable ({type(e).__name__}) - run `docker compose up -d`"
        )
    yield s
    await s.drop()
    await s.close()


async def test_insert_and_count(store):
    r = await store.upsert_document(HANDBOOK)
    assert r.inserted_chunks == 3 and not r.skipped_duplicate
    assert await store.count() == 3


async def test_search_ranks_most_similar_first(store):
    await store.upsert_document(HANDBOOK)
    results = await store.search(normalize(np.array([1.0, 0.0, 0.0])), k=2)  # "laptop" query
    assert results[0].chunk.text == "Return the laptop within 10 days."
    assert results[0].score > results[1].score
    assert 0.9 < results[0].score <= 1.0001
    assert results[0].chunk.page == 1 and results[0].chunk.source_file == "handbook.pdf"


async def test_metadata_filter(store):
    await store.upsert_document(HANDBOOK)
    await store.upsert_document(FAQ)
    laptop_query = normalize(np.array([1.0, 0.0, 0.0]))
    results = await store.search(laptop_query, k=5, filters=SearchFilter(source_files=["faq.md"]))
    assert [r.chunk.source_file for r in results] == ["faq.md"]


async def test_duplicate_upload_is_skipped(store):
    await store.upsert_document(HANDBOOK)
    r = await store.upsert_document(HANDBOOK)
    assert r.skipped_duplicate
    assert await store.count() == 3


async def test_new_version_replaces_old(store):
    await store.upsert_document(HANDBOOK)
    v2 = make_doc("handbook.pdf", "v2", [("Return the laptop within 5 days.", [1.0, 0.0, 0.0])])
    r = await store.upsert_document(v2)
    assert r.replaced_versions == ["handbook.pdf-v1"]
    assert await store.count() == 1
    top = (await store.search(normalize(np.array([1.0, 0.0, 0.0])), k=1))[0]
    assert top.chunk.text == "Return the laptop within 5 days."  # stale text is gone


async def test_delete_document(store):
    await store.upsert_document(HANDBOOK)
    await store.upsert_document(FAQ)
    assert await store.delete_document("faq.md-v1") == 1
    assert await store.count() == 3


@pytest.mark.parametrize("kind", ["pgvector", "qdrant"])
async def test_dimension_mismatch_is_detected(kind):
    name = f"test_{uuid.uuid4().hex[:8]}"
    try:
        first = await (_pg(3, name) if kind == "pgvector" else _qd(3, name))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{kind} not reachable ({type(e).__name__})")
    try:
        with pytest.raises(DimensionMismatch):
            await (_pg(5, name) if kind == "pgvector" else _qd(5, name))
    finally:
        await first.drop()
        await first.close()
