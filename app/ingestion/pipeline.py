"""Ingestion pipeline: file -> clean text -> chunks -> vectors.

    load_file()  ->  chunk_document()  ->  embedder.embed_documents()

Phase 3 adds the last step: saving chunks + vectors in a vector database.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.embeddings.base import Embedder
from app.ingestion.chunkers import Chunk, Chunker, chunk_document
from app.ingestion.loaders import load_file


@dataclass
class IngestedDocument:
    doc_id: str
    source_file: str
    chunks: list[Chunk]
    vectors: np.ndarray  # shape (len(chunks), embedder.dim)


def ingest_file(path: str | Path, chunker: Chunker, embedder: Embedder) -> IngestedDocument:
    doc = load_file(path)
    chunks = chunk_document(doc, chunker)
    vectors = (
        embedder.embed_documents([c.text for c in chunks])
        if chunks
        else np.empty((0, embedder.dim))
    )
    return IngestedDocument(doc.doc_id, doc.source_file, chunks, vectors)
