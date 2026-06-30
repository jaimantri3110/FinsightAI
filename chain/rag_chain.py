"""
chain/rag_chain.py
------------------
Orchestrates the full RAG pipeline for a single user turn.

Pipeline steps:
    1. Load conversation history for the session.
    2. Rewrite the query using the conversation history (if any).
    3. Run hybrid search (dense + BM25 + RRF fusion).
    4. Build the final prompt from context + history + query.
    5. Call the LLM via OpenRouter and receive the answer.
    6. Parse citations mentioned in the answer.
    7. Append the turn to session memory (capped at 10 turns).
    8. Return a structured response dict.

Session memory is kept in a module-level dict.  This is intentionally simple
(in-process, non-persistent).  For production, replace with Redis or a DB.
"""

import logging
import re
from typing import Optional

import llm
from chain.prompt_builder import build_prompt
from chain.rewriter import rewrite_query
from ingestion.embedder import get_collection
from retrieval.dense import _build_where_clause
from retrieval.fusion import hybrid_search

logger = logging.getLogger(__name__)

# ─── Session memory ────────────────────────────────────────────────────────────
# { session_id: [ {"role": "user"|"assistant", "content": "..."}, ... ] }
_session_store: dict[str, list[dict]] = {}

_MAX_HISTORY_TURNS = 10  # Drop oldest pair when this limit is reached
_FALLBACK_PHRASE = "I don't have enough information in the provided documents."
_DOC_OVERVIEW_CHUNKS = 20  # How many page-ordered chunks to feed on fallback

# Matches citations the LLM is instructed to emit: [doc_name, section, Page N]
_CITATION_RE = re.compile(
    r"\[([^\],]+?),\s*([^\],]+?),\s*[Pp]age[s]?\s*[\d\-–]+\]"
)


def _get_doc_overview_chunks(filters: Optional[dict], n: int = _DOC_OVERVIEW_CHUNKS) -> list[dict]:
    """Fetch the first N chunks from ChromaDB ordered by page number.

    Used as fallback context when hybrid search fails to find relevant chunks
    for broad meta-questions (e.g. "what is this document about?").

    Args:
        filters: Optional metadata filters to scope to specific documents.
        n: Maximum number of chunks to return.

    Returns:
        List of chunk dicts sorted by page_start ascending.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    where = _build_where_clause(filters)
    kwargs: dict = {"include": ["documents", "metadatas"]}
    if where:
        kwargs["where"] = where

    try:
        result = collection.get(**kwargs)
    except Exception as exc:
        logger.warning("Doc overview fetch failed: %s", exc)
        return []

    docs = result.get("documents") or []
    metas = result.get("metadatas") or []

    combined = sorted(zip(metas, docs), key=lambda x: x[0].get("page_start", 0))
    return [{"text": doc, "metadata": meta} for meta, doc in combined[:n]]


def _extract_citations(answer_text: str, chunks: list[dict]) -> list[dict]:
    """Parse citation references from the answer and map them to chunk metadata.

    The model is instructed to cite sources in the format:
        [doc_name, section, Page N]
    This function uses a regex to find all such citations and returns the
    metadata of the matching chunks.  Falls back to returning all retrieved
    chunks when no explicit citation is parsed (e.g. the model answered
    without citing, or used a slightly different format).

    Args:
        answer_text: The raw answer string from the LLM.
        chunks: Retrieved context chunks (each has a 'metadata' dict).

    Returns:
        Deduplicated list of metadata dicts for cited sources.
    """
    # Build a doc_name → metadata lookup from the retrieved chunks.
    chunks_by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        dn = meta.get("doc_name", "")
        if dn:
            chunks_by_doc.setdefault(dn, []).append(meta)

    cited: list[dict] = []
    seen_ids: set[str] = set()

    for match in _CITATION_RE.finditer(answer_text):
        cited_doc = match.group(1).strip()

        # Exact match first; then partial match for truncated doc names.
        matched_metas = chunks_by_doc.get(cited_doc) or next(
            (
                metas
                for dn, metas in chunks_by_doc.items()
                if cited_doc in dn or dn in cited_doc
            ),
            None,
        )
        if matched_metas:
            for meta in matched_metas:
                cid = meta.get("chunk_id", "")
                if cid not in seen_ids:
                    cited.append(meta)
                    seen_ids.add(cid)

    # Fallback: return all retrieved sources when no citation was parsed.
    if not cited:
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            cid = meta.get("chunk_id", "")
            if cid not in seen_ids:
                cited.append(meta)
                seen_ids.add(cid)

    return cited


def get_session_history(session_id: str) -> list[dict]:
    """Return the conversation history for a given session.

    Args:
        session_id: Unique session identifier.

    Returns:
        List of turn dicts for this session (may be empty).
    """
    return _session_store.get(session_id, [])


def clear_session(session_id: str) -> None:
    """Clear the conversation history for a given session.

    Args:
        session_id: Unique session identifier.
    """
    _session_store.pop(session_id, None)
    logger.info("Session cleared: %s", session_id)


def answer(
    question: str,
    session_id: str,
    filters: Optional[dict] = None,
) -> dict:
    """Run the full RAG pipeline and return a structured response.

    Args:
        question: User's raw question string.
        session_id: Identifier for the current conversation session.
        filters: Optional metadata filters (company, fiscal_year, doc_type).

    Returns:
        Dict with keys:
            - answer (str): LLM-generated answer.
            - sources (list[dict]): Metadata of cited/retrieved chunks.
            - session_id (str): The session ID.
            - rewritten_query (str): The (possibly rewritten) query used.
    """
    # ── 1. Load history ───────────────────────────────────────────────────────
    history = _session_store.get(session_id, [])
    logger.info("Session %s | history turns: %d | question: %.80s", session_id, len(history), question)

    # ── 2. Rewrite query ──────────────────────────────────────────────────────
    rewritten = rewrite_query(history, question)

    # ── 3. Hybrid search ──────────────────────────────────────────────────────
    chunks = hybrid_search(rewritten, filters=filters, top_k=8)
    logger.info("Retrieved %d chunks for query: %.80s", len(chunks), rewritten)

    # ── 4. Build prompt ───────────────────────────────────────────────────────
    prompt = build_prompt(rewritten, chunks, history)

    # ── 5. Call LLM via OpenRouter ────────────────────────────────────────────
    try:
        answer_text = llm.call_llm(prompt)
    except Exception as exc:
        logger.error("LLM API call failed: %s", exc)
        answer_text = (
            "I'm sorry, I encountered an error while generating the answer. "
            "Please check your OPENROUTER_API_KEY and try again."
        )

    # ── 5b. Fallback: retry with document overview if RAG had no answer ───────
    if answer_text.strip() == _FALLBACK_PHRASE:
        logger.info("RAG fallback triggered — retrying with doc overview chunks.")
        overview_chunks = _get_doc_overview_chunks(filters)
        if overview_chunks:
            fallback_prompt = build_prompt(rewritten, overview_chunks, history)
            try:
                fallback_answer = llm.call_llm(fallback_prompt)
                if fallback_answer.strip() != _FALLBACK_PHRASE:
                    answer_text = fallback_answer
                    chunks = overview_chunks  # update sources to reflect fallback
            except Exception as exc:
                logger.warning("Fallback LLM call failed: %s", exc)

    # ── 6. Parse citations ────────────────────────────────────────────────────
    sources = _extract_citations(answer_text, chunks)

    # ── 7. Update session memory ──────────────────────────────────────────────
    if session_id not in _session_store:
        _session_store[session_id] = []

    _session_store[session_id].append({"role": "user", "content": question})
    _session_store[session_id].append({"role": "assistant", "content": answer_text})

    # Cap at MAX_HISTORY_TURNS pairs (each pair = 2 entries)
    max_entries = _MAX_HISTORY_TURNS * 2
    if len(_session_store[session_id]) > max_entries:
        _session_store[session_id] = _session_store[session_id][-max_entries:]

    logger.info("Session %s | answer generated (%d chars).", session_id, len(answer_text))

    return {
        "answer": answer_text,
        "sources": sources,
        "session_id": session_id,
        "rewritten_query": rewritten,
    }
