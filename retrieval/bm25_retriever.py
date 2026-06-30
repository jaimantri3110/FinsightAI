"""
retrieval/bm25_retriever.py
---------------------------
Keyword-based (sparse) retrieval using BM25Okapi from the rank_bm25 library.

The BM25 index is built in-memory from all documents currently stored in
ChromaDB.  It must be (re)built at application startup and whenever new
documents are ingested.

Improvements over naive implementation:
- NLTK stopword removal: common English function words are stripped before
  indexing and querying, reducing noise in BM25 scoring.
- PorterStemmer: conflates inflected forms ("revenues" → "revenu") so queries
  and documents match regardless of morphological variation.
- Metadata filtering: search() accepts the same filters dict as dense_search()
  and restricts scored results to matching chunks, preventing cross-document
  contamination when a company or fiscal-year filter is active.

Responsibilities:
- Load all chunk texts from ChromaDB into memory on build_index().
- Build a BM25Okapi index over stemmed, stop-word-filtered tokens.
- Expose search(query, top_k, filters) -> list of standardised result dicts.
- Normalise BM25 scores to the [0, 1] range.
"""

import logging
from typing import Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

from ingestion.embedder import get_collection

logger = logging.getLogger(__name__)

# ─── NLTK resources ───────────────────────────────────────────────────────────

try:
    _STOP_WORDS: set[str] = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    _STOP_WORDS = set(stopwords.words("english"))

_STEMMER = PorterStemmer()


def _tokenize(text: str) -> list[str]:
    """Tokenize text with stopword removal and Porter stemming.

    Args:
        text: Raw text string.

    Returns:
        List of normalised tokens suitable for BM25 indexing and querying.
    """
    tokens = text.lower().split()
    return [
        _STEMMER.stem(t)
        for t in tokens
        if t not in _STOP_WORDS and len(t) > 1
    ]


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

    result = collection.get(include=["documents", "metadatas"], limit=total)
    _corpus_texts = result.get("documents") or []
    _corpus_metadatas = result.get("metadatas") or []

    tokenised = [_tokenize(text) for text in _corpus_texts]
    _bm25_index = BM25Okapi(tokenised)

    logger.info("BM25 index built with %d documents.", len(_corpus_texts))
    return len(_corpus_texts)


def search(
    query: str,
    top_k: int = 10,
    filters: Optional[dict] = None,
) -> list[dict]:
    """Run a BM25 keyword search over the in-memory index.

    Applies the same metadata filters as dense_search() so hybrid fusion
    always operates on a coherent, filter-consistent candidate pool.

    Args:
        query: Natural-language query string.
        top_k: Maximum number of results to return.
        filters: Optional filter dict with keys company, fiscal_year, doc_type.
                 Only chunks whose metadata matches all supplied non-None values
                 are included in the results.

    Returns:
        List of result dicts, each containing:
            - text (str): The chunk text.
            - metadata (dict): Chunk metadata.
            - score (float): Normalised BM25 score in [0, 1].
    """
    if _bm25_index is None or not _corpus_texts:
        logger.warning("BM25 index is not built. Call build_index() first.")
        return []

    tokenised_query = _tokenize(query)
    if not tokenised_query:
        logger.debug("BM25 query produced no tokens after normalisation.")
        return []

    raw_scores = _bm25_index.get_scores(tokenised_query)

    # Build the set of valid indices based on active metadata filters.
    active_filters = {k: v for k, v in (filters or {}).items() if v}
    if active_filters:
        valid_indices = {
            i
            for i, meta in enumerate(_corpus_metadatas)
            if all(meta.get(k) == v for k, v in active_filters.items())
        }
    else:
        valid_indices = set(range(len(raw_scores)))

    # Sort filtered results by descending BM25 score.
    scored = sorted(
        ((i, s) for i, s in enumerate(raw_scores) if i in valid_indices and s > 0),
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    if not scored:
        logger.debug("BM25 returned no positive-score results for query: %.60s", query)
        return []

    max_score = float(scored[0][1])

    output: list[dict] = []
    for idx, raw_score in scored:
        output.append(
            {
                "text": _corpus_texts[idx],
                "metadata": _corpus_metadatas[idx] if idx < len(_corpus_metadatas) else {},
                "score": raw_score / max_score,
            }
        )

    logger.debug("BM25 search returned %d results for query: %.60s", len(output), query)
    return output
