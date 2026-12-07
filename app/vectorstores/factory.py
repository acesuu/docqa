"""Pick the vector store from config (VECTOR_STORE=pgvector | qdrant)."""

from app.config import Settings, get_settings
from app.vectorstores.base import VectorStore
from app.vectorstores.pgvector_store import PgVectorStore
from app.vectorstores.qdrant_store import QdrantStore


async def get_vector_store(settings: Settings | None = None) -> VectorStore:
    s = settings or get_settings()
    if s.vector_store == "qdrant":
        return await QdrantStore.connect(s.qdrant_url, s.embedding_dim)
    return await PgVectorStore.connect(s.database_url, s.embedding_dim)
