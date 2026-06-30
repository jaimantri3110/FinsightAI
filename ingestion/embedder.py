"""
ingestion/embedder.py
---------------------
Embeds text chunks using sentence-transformers and stores them in ChromaDB.

Responsibilities:
- Load the all-MiniLM-L6-v2 embedding model once (singleton).
- Maintain a persistent ChromaDB collection called 'financial_docs'.
- Write each chunk (text + embedding + metadata) to ChromaDB.
- Maintain registry.json with high-level document metadata.
- Expose ingest_pdf(file_path) as the single public entry point.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

from ingestion.chunker import chunk_pages
from ingestion.pdf_parser import parse_pdf

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────

_BASE_DIR = Path(__file__).resolve().parent.parent
_CHROMA_DIR = str(_BASE_DIR / "chroma_store")
_REGISTRY_PATH = _BASE_DIR / "registry.json"

# ─── Singletons (initialised lazily) ─────────────────────────────────────────

_embedding_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.ClientAPI] = None
_chroma_collection = None


def _get_embedding_model() -> SentenceTransformer:
    """Return the sentence-transformer model, loading it on first call.

    Returns:
        Loaded SentenceTransformer instance.
    """
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading sentence-transformer model BAAI/bge-base-en-v1.5 …")
        _embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
        logger.info("Embedding model loaded.")
    return _embedding_model


def _get_chroma_collection():
    """Return the ChromaDB collection, initialising the client on first call.

    Returns:
        ChromaDB Collection object.
    """
    global _chroma_client, _chroma_collection
    if _chroma_collection is None:
        os.makedirs(_CHROMA_DIR, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=_CHROMA_DIR)
        _chroma_collection = _chroma_client.get_or_create_collection(
            name="financial_docs",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection 'financial_docs' ready (%d items).",
            _chroma_collection.count(),
        )
    return _chroma_collection


# ─── Registry helpers ─────────────────────────────────────────────────────────

def _load_registry() -> list[dict]:
    """Load the document registry from registry.json.

    Returns:
        List of registry entry dicts.
    """
    if _REGISTRY_PATH.exists():
        try:
            with open(_REGISTRY_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except json.JSONDecodeError:
            logger.warning("registry.json is malformed; starting with empty registry.")
    return []


def _save_registry(entries: list[dict]) -> None:
    """Persist the registry list to registry.json.

    Args:
        entries: List of registry entry dicts to save.
    """
    with open(_REGISTRY_PATH, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=2, ensure_ascii=False)


# ─── Public API ───────────────────────────────────────────────────────────────

def ingest_pdf(file_path: str) -> dict:
    """Parse, chunk, embed, and store a PDF document end-to-end.

    Steps:
        1. Parse PDF pages with pdf_parser.
        2. Chunk pages with chunker (includes Gemini metadata extraction).
        3. Embed each chunk with sentence-transformers.
        4. Upsert chunks into ChromaDB.
        5. Update registry.json.

    Args:
        file_path: Path to the PDF file to ingest.

    Returns:
        Dict with keys: doc_id, doc_name, company, fiscal_year, doc_type,
        chunk_count, ingested_at.

    Raises:
        ValueError: If the file is not a PDF or cannot be parsed.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    doc_name = path.name
    logger.info("Starting ingestion for: %s", doc_name)

    # ── Parse ─────────────────────────────────────────────────────────────────
    pages = parse_pdf(file_path)
    if not pages:
        raise ValueError(f"No text could be extracted from: {file_path}")

    # ── Chunk ─────────────────────────────────────────────────────────────────
    chunks = chunk_pages(pages, doc_name=doc_name)
    if not chunks:
        raise ValueError(f"Chunker produced no chunks for: {file_path}")

    # ── Embed & upsert ────────────────────────────────────────────────────────
    model = _get_embedding_model()
    collection = _get_chroma_collection()

    texts = [c["text"] for c in chunks]
    logger.info("Embedding %d chunks …", len(texts))
    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    # Use chunk_id from metadata as the ChromaDB document ID
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    logger.info("Upserted %d chunks into ChromaDB.", len(chunks))

    # ── Registry entry ────────────────────────────────────────────────────────
    first_meta = chunks[0]["metadata"]
    doc_id = str(uuid.uuid4())
    entry = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "company": first_meta.get("company", "Unknown"),
        "fiscal_year": first_meta.get("fiscal_year", "Unknown"),
        "doc_type": first_meta.get("doc_type", "other"),
        "chunk_count": len(chunks),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }

    registry = _load_registry()
    # Remove previous entry for same doc_name if re-ingesting
    registry = [r for r in registry if r.get("doc_name") != doc_name]
    registry.append(entry)
    _save_registry(registry)

    logger.info("Registry updated. doc_id=%s", doc_id)
    return entry


def get_collection():
    """Expose the ChromaDB collection for use by retrieval modules.

    Returns:
        ChromaDB Collection object.
    """
    return _get_chroma_collection()
