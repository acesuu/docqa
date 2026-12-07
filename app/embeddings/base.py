"""Embedder interface.

An embedding model turns text into a fixed-length list of numbers (a vector).
Texts with similar MEANING get vectors that point in similar directions -
"laptop" and "computer" end up close, "laptop" and "holiday" far apart.

`dim` (dimension) = how many numbers per vector:
  - bge-small: 384   -> small, fast, cheap to store
  - Gemini:    768 here (up to 3072) -> captures more nuance, costs more storage
A vector DB column has a FIXED dimension, so you can't mix models in one
index - changing the embedding model means re-embedding every document.

Two methods, because some models embed questions and documents differently
(bge adds an instruction prefix to queries; Gemini uses a task_type).
"""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Shape (len(texts), dim). Rows are L2-normalized (length 1)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Shape (dim,). L2-normalized."""
        ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1. Then cosine similarity == dot product,
    which is cheaper to compute and lets vector DBs use inner-product search."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Similarity of one query vector against many rows (all normalized)."""
    return matrix @ query
