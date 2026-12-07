"""Local embeddings with fastembed (ONNX runtime - no PyTorch, no GPU, no API key).

BAAI/bge-small-en-v1.5: 384 dimensions, ~130 MB, strong quality for its size.
The model is downloaded once on first use and cached in .cache/fastembed.

Why local? Free, private (documents never leave the machine), no rate limits,
and no network latency. Trade-off: uses our own CPU/RAM, and quality is a bit
below the best hosted models.
"""

from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from app.embeddings.base import normalize

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "fastembed"


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        self.name = model_name
        self._model = TextEmbedding(model_name, cache_dir=str(CACHE_DIR))
        self.batch_size = batch_size
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        # Batching: embed many texts per model call - much faster than one by one.
        vectors = np.array(list(self._model.embed(texts, batch_size=self.batch_size)))
        return normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        # query_embed adds bge's query instruction prefix automatically.
        return normalize(np.array(next(iter(self._model.query_embed(text)))))
