"""
retrieval/bm25_retriever.py
---------------------------
Keyword-based (sparse) retrieval using BM25Okapi from the rank_bm25 library.

The BM25 index is built in-memory from all documents currently stored in
ChromaDB.  It must be (re)built at application startup and whenever new
documents are ingested.

Responsibilities:
- Load all chunk texts from ChromaDB into memory on build_index().
- Build a BM25Okapi index over those texts.
- Expose search(query, top_k) -> list of standardised result dicts.
- Normalise BM25 scores to the [0, 1] range.
"""

import logging
from typing import Optional

from rank_bm25 import BM25Okapi

from ingestion.embedder import get_collection

logger = logging.getLogger(__name__)

# ─── Module-level index state ─────────────────────────────────────────────────

_bm25_index: Optional[BM25Okapi] = None
_corpus_texts: list[str] = []
_corpus_metadatas: list[dict] = []


def build_index() -> int:
    """Load all documents from ChromaDB and build the BM25 index in memory.

    This function must be called:
    - At FastAPI application startup (via the lifespan event).
    - After each new document is ingested so results stay current.

    Returns:
        Number of documents indexed.
    """
    global _bm25_index, _corpus_texts, _corpus_metadatas

    collection = get_collection()
    total = collection.count()

    if total == 0:
        logger.warning("BM25: ChromaDB collection is empty. Index will be empty.")
        _bm25_index = None
        _corpus_texts = []
        _corpus_metadatas = []
        return 0

    logger.info("BM25: Loading %d documents from ChromaDB …", total)

    # Fetch all documents in a single call (ChromaDB supports large fetches)
    result = collection.get(include=["documents", "metadatas"], limit=total)
    _corpus_texts = result.get("documents") or []
    _corpus_metadatas = result.get("metadatas") or []

    # Tokenise: simple whitespace split (sufficient for BM25)
    tokenised = [text.lower().split() for text in _corpus_texts]
    _bm25_index = BM25Okapi(tokenised)

    logger.info("BM25 index built with %d documents.", len(_corpus_texts))
    return len(_corpus_texts)


def search(query: str, top_k: int = 10) -> list[dict]:
    """Run a BM25 keyword search over the in-memory index.

    Args:
        query: Natural-language query string.
        top_k: Maximum number of results to return.

    Returns:
        List of result dicts, each containing:
            - text (str): The chunk text.
            - metadata (dict): Chunk metadata.
            - score (float): Normalised BM25 score in [0, 1].
    """
    if _bm25_index is None or not _corpus_texts:
        logger.warning("BM25 index is not built. Call build_index() first.")
        return []

    tokenised_query = query.lower().split()
    raw_scores = _bm25_index.get_scores(tokenised_query)

    # Normalise scores to [0, 1]
    max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
    if max_score == 0.0:
        logger.debug("BM25 returned all-zero scores for query: %.60s", query)
        return []

    # Pair scores with indices, sort descending, take top_k
    scored = sorted(enumerate(raw_scores), key=lambda x: x[1], reverse=True)[:top_k]

    output: list[dict] = []
    for idx, raw_score in scored:
        if raw_score <= 0:
            continue
        output.append(
            {
                "text": _corpus_texts[idx],
                "metadata": _corpus_metadatas[idx] if idx < len(_corpus_metadatas) else {},
                "score": raw_score / max_score,
            }
        )

    logger.debug("BM25 search returned %d results for query: %.60s", len(output), query)
    return output
