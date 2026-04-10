"""
api/main.py
-----------
FastAPI application for FinSight AI.

Endpoints:
    POST /ingest          — Upload and ingest a PDF document
    POST /query           — Ask a question against ingested documents
    GET  /documents       — List all ingested documents
    GET  /history/{id}    — Retrieve conversation history for a session
    DELETE /documents/{id} — Remove a document from the index
    GET  /health          — Health check with collection stats

The application uses a lifespan context manager to:
    - Rebuild the BM25 index from ChromaDB on startup.
    - Log the startup/shutdown events.

Request logging middleware records endpoint, latency (ms), and timestamp
to both the console and logs/app.log.
"""

import json
import logging
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Load .env FIRST — before any project module is imported — so GEMINI_API_KEY
# is in os.environ when chunker / rewriter / rag_chain are first imported.
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ─── Logging setup ────────────────────────────────────────────────────────────

_BASE_DIR = Path(__file__).resolve().parent.parent
_LOG_DIR = _BASE_DIR / "logs"
_LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(str(_LOG_DIR / "app.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger("finsight.api")

# ─── Deferred imports (after logging is configured) ───────────────────────────
from chain.rag_chain import answer as rag_answer  # noqa: E402
from chain.rag_chain import get_session_history  # noqa: E402
from ingestion.embedder import _load_registry, _save_registry, get_collection  # noqa: E402
from ingestion.embedder import ingest_pdf as _ingest_pdf  # noqa: E402
from retrieval.bm25_retriever import build_index as _build_bm25  # noqa: E402

# ─── Pydantic request / response models ──────────────────────────────────────


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str
    session_id: str
    filters: dict = {}


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""

    answer: str
    sources: list[dict]
    session_id: str
    rewritten_query: str


# ─── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context: runs startup logic, then yields, then shutdown."""
    logger.info("FinSight AI API starting up …")
    try:
        count = _build_bm25()
        logger.info("BM25 index ready with %d documents.", count)
    except Exception as exc:
        logger.warning("BM25 index build failed on startup (will retry on first query): %s", exc)
    yield
    logger.info("FinSight AI API shutting down.")


# ─── Application ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="FinSight AI",
    description="Financial document intelligence — RAG-powered Q&A over uploaded PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request logging middleware ───────────────────────────────────────────────


@app.middleware("http")
async def log_requests(request, call_next):
    """Log endpoint, latency (ms), and timestamp for every request."""
    start = time.time()
    response = await call_next(request)
    latency_ms = int((time.time() - start) * 1000)
    logger.info(
        "REQUEST | %s %s | status=%d | latency=%dms",
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
    )
    return response


# ─── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health", summary="Health check")
async def health():
    """Return API health status and collection statistics.

    Returns:
        Dict with status, documents_indexed, and chroma_collection_size.
    """
    try:
        collection = get_collection()
        chroma_size = collection.count()
    except Exception:
        chroma_size = -1

    registry = _load_registry()

    return {
        "status": "ok",
        "documents_indexed": len(registry),
        "chroma_collection_size": chroma_size,
    }


@app.post("/ingest", summary="Ingest a PDF document")
async def ingest(file: UploadFile = File(...)):
    """Upload a PDF and run the full ingestion pipeline.

    The file is saved to a temporary location, processed, then removed.

    Args:
        file: The uploaded PDF file (multipart/form-data).

    Returns:
        Dict with doc_id, company, fiscal_year, doc_type, chunk_count.

    Raises:
        400: If the file is not a PDF.
        500: If ingestion fails for any reason.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported. Please upload a .pdf file.",
        )

    # Save to a temp file so pdfplumber can open it by path
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    # Rename temp file to preserve original filename (used as doc_name)
    target_path = Path(tmp_path).parent / file.filename
    os.rename(tmp_path, target_path)

    try:
        result = _ingest_pdf(str(target_path))
        # Rebuild BM25 index so new document is immediately searchable
        _build_bm25()
        logger.info("Ingested: %s | company=%s | chunks=%d", file.filename, result.get("company"), result.get("chunk_count"))
        return {"success": True, **result}
    except Exception as exc:
        logger.error("Ingestion failed for %s: %s", file.filename, exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    finally:
        target_path.unlink(missing_ok=True)


@app.post("/query", response_model=QueryResponse, summary="Ask a question")
async def query(req: QueryRequest):
    """Answer a natural-language question using the RAG pipeline.

    Args:
        req: QueryRequest with question, session_id, and optional filters.

    Returns:
        QueryResponse with answer, sources, session_id, and rewritten_query.

    Raises:
        400: If question or session_id is empty.
        500: If the RAG pipeline fails.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    if not req.session_id.strip():
        raise HTTPException(status_code=400, detail="session_id must not be empty.")

    try:
        result = rag_answer(
            question=req.question,
            session_id=req.session_id,
            filters=req.filters or None,
        )
        return QueryResponse(**result)
    except Exception as exc:
        logger.error("Query failed for session %s: %s", req.session_id, exc)
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.get("/documents", summary="List ingested documents")
async def list_documents():
    """Return all documents currently tracked in the registry.

    Returns:
        List of registry entry dicts.
    """
    return _load_registry()


@app.get("/history/{session_id}", summary="Get session conversation history")
async def history(session_id: str):
    """Return the conversation history for a given session ID.

    Args:
        session_id: The session identifier.

    Returns:
        List of turn dicts with 'role' and 'content'.
    """
    turns = get_session_history(session_id)
    return {"session_id": session_id, "history": turns}


@app.delete("/documents/{doc_id}", summary="Delete a document")
async def delete_document(doc_id: str):
    """Remove a document from ChromaDB and the registry.

    All ChromaDB chunks whose metadata contains doc_id = doc_id will be
    deleted.  The registry entry for this doc_id is also removed.

    Args:
        doc_id: The document's UUID from the registry.

    Returns:
        Dict with success status and the deleted doc_id.

    Raises:
        404: If doc_id is not found in the registry.
        500: If deletion fails.
    """
    registry = _load_registry()
    entry = next((r for r in registry if r.get("doc_id") == doc_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    doc_name = entry.get("doc_name", "")

    try:
        collection = get_collection()
        # Fetch IDs of all chunks for this document
        result = collection.get(where={"doc_name": {"$eq": doc_name}}, include=[])
        ids_to_delete = result.get("ids", [])
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            logger.info("Deleted %d chunks for doc_name=%s", len(ids_to_delete), doc_name)

        # Update registry
        updated_registry = [r for r in registry if r.get("doc_id") != doc_id]
        _save_registry(updated_registry)

        # Rebuild BM25 index after deletion
        _build_bm25()

        return {"success": True, "doc_id": doc_id, "deleted_chunks": len(ids_to_delete)}
    except Exception as exc:
        logger.error("Deletion failed for doc_id=%s: %s", doc_id, exc)
        raise HTTPException(status_code=500, detail=f"Deletion failed: {exc}") from exc
