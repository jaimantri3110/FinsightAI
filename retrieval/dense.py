"""
retrieval/dense.py
------------------
Dense (semantic) retrieval from ChromaDB using sentence-transformer embeddings.

Responsibilities:
- Embed the user's query with the same model used during ingestion.
- Query the ChromaDB 'financial_docs' collection for nearest neighbours.
- Support optional metadata filters (company, fiscal_year, doc_type).
- Discard candidates below a minimum cosine similarity threshold.
- Return results as a list of standardised dicts.

Model: BAAI/bge-base-en-v1.5
    768-dimensional embeddings, ~10% better nDCG@10 than all-MiniLM-L6-v2 on
    MTEB retrieval benchmarks, 512-token context window (vs 256).
    v1.5 does not require a query instruction prefix.
"""

import logging
from typing import Optional

from sentence_transformers import SentenceTransformer

from ingestion.embedder import get_collection

logger = logging.getLogger(__name__)

_embedding_model: Optional[SentenceTransformer] = None

# Chunks with cosine similarity below this value are excluded from results.
# Prevents irrelevant content from polluting the fusion stage.
_MIN_SIMILARITY = 0.3


def _get_model() -> SentenceTransformer:
    """Return the embedding model singleton.

    Returns:
        Loaded SentenceTransformer instance.
    """
    global _embedding_model
    if _embedding_model is None:
        logger.info("Dense retriever: loading sentence-transformer model BAAI/bge-base-en-v1.5 …")
        _embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    return _embedding_model


def _build_where_clause(filters: Optional[dict]) -> Optional[dict]:
    """Convert a user-facing filters dict into a ChromaDB where clause.

    ChromaDB requires the $and / $or operators when combining multiple
    conditions, and a bare equality dict when there is only one condition.

    Args:
        filters: Dict with optional keys: company, fiscal_year, doc_type.

    Returns:
        ChromaDB-compatible where dict, or None if no filters are provided.
    """
    if not filters:
        return None

    conditions = []
    for key in ("company", "fiscal_year", "doc_type"):
        value = filters.get(key)
        if value:
            conditions.append({key: {"$eq": value}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def dense_search(
    query: str,
    top_k: int = 10,
    filters: Optional[dict] = None,
) -> list[dict]:
    """Perform dense semantic search against the ChromaDB collection.

    Args:
        query: Natural-language query string.
        top_k: Maximum number of results to return.
        filters: Optional filter dict with keys company, fiscal_year, doc_type.

    Returns:
        List of result dicts (cosine similarity >= _MIN_SIMILARITY), each with:
            - text (str): The chunk text.
            - metadata (dict): Chunk metadata from ChromaDB.
            - score (float): Cosine similarity score (0–1, higher is better).
    """
    model = _get_model()
    collection = get_collection()

    if collection.count() == 0:
        logger.warning("ChromaDB collection is empty; dense search returning no results.")
        return []

    query_embedding = model.encode([query], show_progress_bar=False).tolist()
    where_clause = _build_where_clause(filters)

    kwargs = {
        "query_embeddings": query_embedding,
        "n_results": min(top_k, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if where_clause:
        kwargs["where"] = where_clause

    try:
        results = collection.query(**kwargs)
    except Exception as exc:
        logger.error("ChromaDB query failed: %s", exc)
        return []

    output: list[dict] = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB cosine distance is in [0, 2]; convert to similarity in [0, 1]
        similarity = max(0.0, 1.0 - dist / 2.0)
        if similarity < _MIN_SIMILARITY:
            continue
        output.append({"text": doc, "metadata": meta, "score": similarity})

    logger.debug("Dense search returned %d results (similarity >= %.2f) for query: %.60s",
                 len(output), _MIN_SIMILARITY, query)
    return output
