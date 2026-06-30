"""
retrieval/fusion.py
-------------------
Hybrid retrieval via Reciprocal Rank Fusion (RRF) + cross-encoder re-ranking.

Pipeline:
1. Fetch top-_RERANK_CANDIDATES results from both dense and BM25 retrievers
   (both now respect the same metadata filters).
2. Merge their ranked lists using RRF (k=60) for deduplication and initial
   ranking without requiring score normalisation across retrievers.
3. Re-rank the fused candidate pool with a cross-encoder (ms-marco-MiniLM-L-6-v2).
   Cross-encoders jointly encode the query and each passage, yielding far more
   accurate relevance scores than bi-encoder cosine similarity or BM25.
4. Return the top_k best chunks as a unified list, scored by the cross-encoder.

References:
    Cormack, Clarke & Buettcher (2009) — "Reciprocal Rank Fusion outperforms
    Condorcet and individual Rank Learning Methods."
"""

import logging
from typing import Optional

from retrieval.bm25_retriever import search as bm25_search
from retrieval.dense import dense_search

logger = logging.getLogger(__name__)

_RRF_K = 60          # Standard RRF constant
_RERANK_CANDIDATES = 20  # Candidate pool size fed to the cross-encoder

# ─── Cross-encoder singleton ──────────────────────────────────────────────────

_reranker = None
_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_reranker():
    """Return the cross-encoder model singleton, loading it on first call.

    Returns:
        Loaded CrossEncoder instance.
    """
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder re-ranker: %s", _RERANKER_MODEL)
        _reranker = CrossEncoder(_RERANKER_MODEL)
        logger.info("Cross-encoder loaded.")
    return _reranker


# ─── RRF helpers ──────────────────────────────────────────────────────────────

def _rrf_score(rank: int, k: int = _RRF_K) -> float:
    """Compute the Reciprocal Rank Fusion score for a single result.

    Args:
        rank: 0-based rank of the document in a ranked list.
        k: RRF constant (default 60).

    Returns:
        RRF score (float, higher is better).
    """
    return 1.0 / (rank + k)


# ─── Public entry point ───────────────────────────────────────────────────────

def hybrid_search(
    query: str,
    filters: Optional[dict] = None,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve, fuse, and re-rank results from dense and BM25 retrievers.

    Args:
        query: Natural-language query string.
        filters: Optional metadata filter dict (company, fiscal_year, doc_type).
                 Applied to both dense and BM25 retrievers.
        top_k: Number of final results to return after re-ranking.

    Returns:
        List of up to top_k result dicts, each containing:
            - text (str): Chunk text.
            - metadata (dict): Chunk metadata.
            - score (float): Cross-encoder relevance score (higher is better).
    """
    # ── 1. Fetch from both retrievers ─────────────────────────────────────────
    dense_results = dense_search(query, top_k=_RERANK_CANDIDATES, filters=filters)
    bm25_results = bm25_search(query, top_k=_RERANK_CANDIDATES, filters=filters)

    logger.debug(
        "Fusion input: dense=%d results, bm25=%d results",
        len(dense_results),
        len(bm25_results),
    )

    # ── 2. RRF fusion keyed by chunk_id ───────────────────────────────────────
    chunk_scores: dict[str, float] = {}
    chunk_data: dict[str, dict] = {}

    def _chunk_key(result: dict) -> str:
        meta = result.get("metadata", {})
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

    # Sort all fused candidates by RRF score to build the re-ranking pool.
    sorted_keys = sorted(chunk_scores, key=lambda k: chunk_scores[k], reverse=True)
    candidates = []
    for key in sorted_keys[:_RERANK_CANDIDATES]:
        item = dict(chunk_data[key])
        item["score"] = chunk_scores[key]
        candidates.append(item)

    if not candidates:
        logger.debug("Hybrid search: no candidates after RRF fusion.")
        return []

    # ── 3. Cross-encoder re-ranking ───────────────────────────────────────────
    reranker = _get_reranker()
    pairs = [(query, c["text"]) for c in candidates]
    ce_scores = reranker.predict(pairs)  # numpy array of floats (raw logits)

    ranked = sorted(zip(ce_scores, candidates), key=lambda x: x[0], reverse=True)

    final: list[dict] = []
    for ce_score, item in ranked[:top_k]:
        item = dict(item)
        item["score"] = float(ce_score)
        final.append(item)

    logger.debug("Hybrid search returning %d re-ranked results.", len(final))
    return final
