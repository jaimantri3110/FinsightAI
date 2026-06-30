"""
api/main.py
-----------
FastAPI application for FinSight AI.

Endpoints:
    POST /ingest                  — Upload a PDF; returns job_id immediately (202)
    GET  /ingest/status/{job_id}  — Poll ingestion job status
    POST /query                   — Ask a question against ingested documents
    GET  /documents               — List all ingested documents
    GET  /history/{id}            — Retrieve conversation history for a session
    DELETE /documents/{id}        — Remove a document from the index
    GET  /health                  — Health check with collection stats

Async design:
    /ingest returns 202 immediately and runs the heavy pipeline
    (PDF parsing, embedding, ChromaDB upsert, BM25 rebuild) in a background
    thread via FastAPI BackgroundTasks so the event loop is never blocked.

    /query is a sync def — FastAPI runs it in a thread pool automatically,
    keeping the event loop free for concurrent requests.

Request logging middleware records endpoint, latency (ms), and timestamp
to both the console and logs/app.log.
"""

import logging
import os
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

# Load .env FIRST — before any project module is imported.
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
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

# ─── In-memory ingestion job store ───────────────────────────────────────────
# Maps job_id → status dict.  Intentionally simple (in-process); for
# production replace with Redis or a database-backed task queue.
_ingest_jobs: dict[str, dict] = {}


def _run_ingest(job_id: str, file_path: str, doc_name: str) -> None:
    """Blocking ingestion worker — runs in a background thread.

    FastAPI's BackgroundTasks executes sync callables in a thread pool
    (via anyio), so this never blocks the event loop.

    Args:
        job_id:    UUID assigned at upload time.
        file_path: Absolute path to the saved PDF (cleaned up here after use).
        doc_name:  Original filename, used only for logging.
    """
    try:
        result = _ingest_pdf(file_path)
        _build_bm25()
        _ingest_jobs[job_id] = {"status": "done", **result}
        logger.info(
            "Ingest job %s complete: %s | chunks=%d",
            job_id, doc_name, result.get("chunk_count", 0),
        )
    except Exception as exc:
        logger.error("Ingest job %s failed for %s: %s", job_id, doc_name, exc)
        _ingest_jobs[job_id] = {"status": "failed", "error": str(exc)}
    finally:
        Path(file_path).unlink(missing_ok=True)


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


@app.post("/ingest", status_code=202, summary="Ingest a PDF document (async)")
async def ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Upload a PDF and start the ingestion pipeline in the background.

    Returns 202 Accepted immediately with a job_id.  Poll
    GET /ingest/status/{job_id} to track progress.

    Args:
        background_tasks: Injected by FastAPI — runs the worker in a thread.
        file: The uploaded PDF file (multipart/form-data).

    Returns:
        Dict with job_id, status='processing', and doc_name.

    Raises:
        400: If the file is not a PDF.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported. Please upload a .pdf file.",
        )

    # Stream upload to a temp file (fast — happens before returning 202).
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    # Rename to preserve the original filename (used as doc_name in metadata).
    target_path = Path(tmp_path).parent / file.filename
    os.rename(tmp_path, target_path)

    job_id = str(uuid.uuid4())
    _ingest_jobs[job_id] = {"status": "processing", "doc_name": file.filename}

    # Hand off to a background thread — event loop is immediately free.
    background_tasks.add_task(_run_ingest, job_id, str(target_path), file.filename)

    logger.info("Ingest job %s queued for: %s", job_id, file.filename)
    return {"job_id": job_id, "status": "processing", "doc_name": file.filename}


@app.get("/ingest/status/{job_id}", summary="Poll ingestion job status")
async def ingest_status(job_id: str):
    """Return the current status of a background ingestion job.

    Args:
        job_id: The UUID returned by POST /ingest.

    Returns:
        Dict with status ('processing' | 'done' | 'failed') and,
        on success, the full ingestion result (company, chunk_count, etc.).

    Raises:
        404: If the job_id is not found.
    """
    job = _ingest_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.post("/query", response_model=QueryResponse, summary="Ask a question")
def query(req: QueryRequest):
    """Answer a natural-language question using the RAG pipeline.

    Declared as a sync def so FastAPI runs it in a thread pool (via anyio),
    keeping the event loop free for concurrent requests during the 4-12 second
    embedding + retrieval + LLM call.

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
