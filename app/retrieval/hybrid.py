"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one.

Problem: vector search gives cosine similarities (0.4-0.9), keyword search gives
ts_rank scores (0.01-0.3). The numbers aren't comparable, so we can't just add them.

RRF ignores the scores and only uses the RANK (1st, 2nd, 3rd...):

    rrf_score(chunk) = sum over lists of  1 / (k + rank_in_that_list)

  - A chunk ranked high in BOTH lists gets the highest total.
  - A chunk found by only one method still gets some credit.
  - k (default 60, from the original paper) dampens the gap between rank 1 and
    rank 2, so one list can't dominate.

Simple, no tuning, and hard to beat - the default fusion method in most systems.
"""

from app.vectorstores.base import SearchResult


def reciprocal_rank_fusion(
    result_lists: list[list[SearchResult]], k: int = 60
) -> list[SearchResult]:
    scores: dict[str, float] = {}
    best: dict[str, SearchResult] = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            cid = result.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            best.setdefault(cid, result)
    ranked = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [SearchResult(best[cid].chunk, scores[cid]) for cid in ranked]
