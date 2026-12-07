"""Reranking with a cross-encoder.

Two kinds of model:
  - Bi-encoder (our embedder): question and chunk are embedded SEPARATELY, then
    compared. Fast - chunk vectors are computed once at ingest - but the model
    never sees question and chunk together, so it misses fine details.
  - Cross-encoder (this file): reads question + chunk TOGETHER and outputs one
    relevance score. Much more accurate, but must run once per (question, chunk)
    pair at query time - far too slow for a million chunks.

So we combine them ("retrieve, then rerank"):
  1. fast search fetches ~20 candidates   (high recall)
  2. cross-encoder re-scores only those 20 (high precision)
  3. keep the top 5 for the LLM

Model: ms-marco-MiniLM-L-6-v2 (~80 MB, runs on CPU via ONNX). Scores are raw
logits: higher = more relevant; only their ORDER matters.
"""

from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.vectorstores.base import SearchResult

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "fastembed"


class CrossEncoderReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        self.name = model_name
        self._model = TextCrossEncoder(model_name, cache_dir=str(CACHE_DIR))

    def rerank(self, query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        if not results:
            return []
        scores = list(self._model.rerank(query, [r.chunk.text for r in results]))
        rescored = [SearchResult(r.chunk, float(s)) for r, s in zip(results, scores, strict=True)]
        return sorted(rescored, key=lambda r: r.score, reverse=True)[:top_k]
