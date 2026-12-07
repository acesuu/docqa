"""Hosted embeddings with Google Gemini (via the OpenAI-compatible endpoint).

gemini-embedding-001 supports Matryoshka truncation: you can ask for fewer
dimensions (768 instead of 3072) and keep most of the quality, saving storage
and search time.

Trade-offs vs local: better quality, no local CPU cost - but every text is sent
over the network (latency, rate limits, and privacy considerations).
"""

import numpy as np
import openai

from app.embeddings.base import normalize

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dim: int = 768,
        batch_size: int = 100,
    ):
        self.name, self.dim, self.batch_size = model_name, dim, batch_size
        self._client = openai.OpenAI(
            api_key=api_key, base_url=GEMINI_BASE_URL, timeout=30, max_retries=3
        )

    def _embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.embeddings.create(
                model=self.name, input=texts[i : i + self.batch_size], dimensions=self.dim
            )
            rows.extend(d.embedding for d in resp.data)
        # Truncated Matryoshka vectors are not unit length -> normalize.
        return normalize(np.array(rows, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]
