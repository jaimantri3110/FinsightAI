"""
retrieval/fusion.py
-------------------
Hybrid retrieval via Reciprocal Rank Fusion (RRF).

RRF combines ranked lists from multiple retrievers without requiring score
normalisation across retrievers.  A document's final score is the sum of
1 / (rank + k) across all lists it appears in.

References:
    Cormack, Clarke & Buettcher (2009) — "Reciprocal Rank Fusion outperforms
    Condorcet and individual Rank Learning Methods."

Responsibilities:
- Call dense retriever and BM25 retriever in parallel.
- Merge their ranked lists using RRF (k=60).
- Deduplicate by chunk_id.
- Return the top_k best chunks as a unified list.
"""

import logging
from typing import Optional

from retrieval.bm25_retriever import search as bm25_search
from retrieval.dense import dense_search

logger = logging.getLogger(__name__)

_RRF_K = 60  # Standard RRF constant; higher values reduce the impact of top ranks


def _rrf_score(rank: int, k: int = _RRF_K) -> float:
    """Compute the Reciprocal Rank Fusion score for a single result.

    Args:
        rank: 0-based rank of the document in a ranked list.
        k: RRF constant (default 60).

    Returns:
        RRF score (float, higher is better).
    """
    return 1.0 / (rank + k)


def hybrid_search(
    query: str,
    filters: Optional[dict] = None,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve and fuse results from dense and BM25 retrievers using RRF.

    Args:
        query: Natural-language query string.
        filters: Optional metadata filter dict (company, fiscal_year, doc_type).
                 Applied to dense retrieval only; BM25 is unfiltered by default.
        top_k: Number of final results to return after fusion.

    Returns:
        List of up to top_k result dicts, each containing:
            - text (str): Chunk text.
            - metadata (dict): Chunk metadata.
            - score (float): Fused RRF score (higher is better).
    """
    # ── Fetch from both retrievers ────────────────────────────────────────────
    dense_results = dense_search(query, top_k=10, filters=filters)
    bm25_results = bm25_search(query, top_k=10)

    logger.debug(
        "Fusion input: dense=%d results, bm25=%d results",
        len(dense_results),
        len(bm25_results),
    )

    # ── Build RRF score map keyed by chunk_id ─────────────────────────────────
    # Also keep the actual chunk data for the final output
    chunk_scores: dict[str, float] = {}
    chunk_data: dict[str, dict] = {}

    def _chunk_key(result: dict) -> str:
        """Return a stable key for a chunk result dict."""
        meta = result.get("metadata", {})
        # Prefer chunk_id; fall back to text hash to handle missing IDs gracefully
        return meta.get("chunk_id") or str(hash(result.get("text", "")))

    for rank, result in enumerate(dense_results):
        key = _chunk_key(result)
        chunk_scores[key] = chunk_scores.get(key, 0.0) + _rrf_score(rank)
        chunk_data[key] = result

    for rank, result in enumerate(bm25_results):
        key = _chunk_key(result)
        chunk_scores[key] = chunk_scores.get(key, 0.0) + _rrf_score(rank)
        if key not in chunk_data:
            chunk_data[key] = result

    # ── Sort by fused RRF score and return top_k ──────────────────────────────
    sorted_keys = sorted(chunk_scores.keys(), key=lambda k: chunk_scores[k], reverse=True)
    final: list[dict] = []
    for key in sorted_keys[:top_k]:
        item = dict(chunk_data[key])
        item["score"] = chunk_scores[key]
        final.append(item)

    logger.debug("Hybrid search returning %d fused results.", len(final))
    return final
