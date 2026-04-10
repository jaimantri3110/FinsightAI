"""
frontend/app.py
---------------
Streamlit chat interface for FinSight AI.

Layout:
    Left sidebar  — PDF upload, ingested documents list, metadata filters, clear-chat.
    Main area     — Chat interface with source citations beneath each answer.

All API communication goes through the FastAPI backend at API_BASE_URL.
Errors are caught and displayed as Streamlit warnings rather than crashing.
"""

import uuid
from typing import Optional

import httpx
import streamlit as st

# ─── Configuration ─────────────────────────────────────────────────────────────

API_BASE_URL = "http://localhost:8000"
REQUEST_TIMEOUT = 120  # seconds; generous for first-query embedding + LLM latency

# ─── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FinSight AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Session state initialisation ─────────────────────────────────────────────

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"|"assistant", "content": ..., "sources": [...], "rewritten": ...}]

if "documents" not in st.session_state:
    st.session_state.documents = []

if "last_uploaded" not in st.session_state:
    st.session_state.last_uploaded = None

# ─── Helper functions ──────────────────────────────────────────────────────────


def _get(endpoint: str) -> Optional[dict | list]:
    """Make a GET request to the API backend.

    Args:
        endpoint: URL path (e.g. '/documents').

    Returns:
        Parsed JSON response or None on error.
    """
    try:
        resp = httpx.get(f"{API_BASE_URL}{endpoint}", timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        st.sidebar.error("Cannot connect to the API. Is `uvicorn api.main:app --reload` running?")
        return None
    except Exception as exc:
        st.sidebar.error(f"API error: {exc}")
        return None


def _post(endpoint: str, **kwargs) -> Optional[dict]:
    """Make a POST request to the API backend.

    Args:
        endpoint: URL path (e.g. '/query').
        **kwargs: Passed directly to httpx.post().

    Returns:
        Parsed JSON response or None on error.
    """
    try:
        resp = httpx.post(f"{API_BASE_URL}{endpoint}", timeout=REQUEST_TIMEOUT, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        st.error("Cannot connect to the API. Is `uvicorn api.main:app --reload` running?")
        return None
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json().get("detail", str(exc))
        st.error(f"API error {exc.response.status_code}: {detail}")
        return None
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
        return None


def _refresh_documents():
    """Fetch the current document list from the API and update session state."""
    docs = _get("/documents")
    if docs is not None:
        st.session_state.documents = docs


def _format_source(meta: dict, index: int) -> str:
    """Format a source metadata dict into a readable Markdown string.

    Args:
        meta: Chunk metadata dict.
        index: 1-based source index.

    Returns:
        Markdown-formatted string.
    """
    doc_name = meta.get("doc_name", "Unknown")
    company = meta.get("company", "")
    section = meta.get("section", "General")
    page_start = meta.get("page_start", "?")
    page_end = meta.get("page_end", page_start)
    doc_type = meta.get("doc_type", "")

    page_str = str(page_start)
    if page_end and page_end != page_start:
        page_str = f"{page_start}–{page_end}"

    parts = [f"**Source {index}**", f"📄 `{doc_name}`"]
    if company:
        parts.append(f"🏢 {company}")
    if doc_type:
        parts.append(f"🗂 {doc_type.replace('_', ' ').title()}")
    parts.append(f"📑 {section}")
    parts.append(f"📃 Page {page_str}")
    return " · ".join(parts)


# ─── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📊 FinSight AI")
    st.caption("Financial Document Intelligence")
    st.divider()

    # ── Document upload ──────────────────────────────────────────────────────
    st.subheader("Upload Document")
    uploaded_file = st.file_uploader(
        "Drop a financial PDF here",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None and uploaded_file.name != st.session_state.last_uploaded:
        with st.spinner(f"Ingesting **{uploaded_file.name}** …"):
            result = _post(
                "/ingest",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            )
        if result and result.get("success"):
            st.session_state.last_uploaded = uploaded_file.name
            st.success(
                f"Ingested **{result.get('doc_name', uploaded_file.name)}**\n\n"
                f"- Company: `{result.get('company', 'N/A')}`\n"
                f"- Type: `{result.get('doc_type', 'N/A')}`\n"
                f"- FY: `{result.get('fiscal_year', 'N/A')}`\n"
                f"- Chunks: `{result.get('chunk_count', 'N/A')}`"
            )
            _refresh_documents()

    st.divider()

    # ── Document list ────────────────────────────────────────────────────────
    st.subheader("Ingested Documents")
    _refresh_documents()

    if st.session_state.documents:
        for doc in st.session_state.documents:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(
                    f"**{doc.get('doc_name', 'N/A')}**\n\n"
                    f"_{doc.get('company', '')} · {doc.get('doc_type', '').replace('_', ' ').title()} · FY {doc.get('fiscal_year', '')}_"
                )
            with col2:
                if st.button("🗑", key=f"del_{doc.get('doc_id')}", help="Delete this document"):
                    with st.spinner("Deleting …"):
                        try:
                            r = httpx.delete(
                                f"{API_BASE_URL}/documents/{doc.get('doc_id')}",
                                timeout=30,
                            )
                            r.raise_for_status()
                            st.success("Deleted.")
                            _refresh_documents()
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Delete failed: {exc}")
    else:
        st.info("No documents ingested yet. Upload a PDF above.")

    st.divider()

    # ── Filters ──────────────────────────────────────────────────────────────
    st.subheader("Search Filters")
    companies = sorted({d.get("company", "") for d in st.session_state.documents if d.get("company")})
    fiscal_years = sorted({d.get("fiscal_year", "") for d in st.session_state.documents if d.get("fiscal_year")})
    doc_types = sorted({d.get("doc_type", "") for d in st.session_state.documents if d.get("doc_type")})

    selected_company = st.selectbox("Company", ["All"] + companies, key="filter_company")
    selected_fy = st.selectbox("Fiscal Year", ["All"] + fiscal_years, key="filter_fy")
    selected_doc_type = st.selectbox("Document Type", ["All"] + doc_types, key="filter_doc_type")

    st.divider()

    # ── Clear chat ───────────────────────────────────────────────────────────
    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.caption(f"Session: `{st.session_state.session_id[:8]}…`")

# ─── Main chat area ────────────────────────────────────────────────────────────

st.title("FinSight AI — Financial Document Q&A")
st.caption(
    "Ask questions about your uploaded financial documents. "
    "All answers are grounded in the uploaded PDFs with source citations."
)

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            # Show rewritten query if it differs from original
            original = msg.get("original_question", "")
            rewritten = msg.get("rewritten_query", "")
            if rewritten and rewritten != original:
                st.caption(f"_Query interpreted as: \"{rewritten}\"_")

            # Show sources in an expander
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
                    for i, meta in enumerate(sources):
                        st.markdown(_format_source(meta, i + 1))
                        if i < len(sources) - 1:
                            st.divider()

# Chat input
if user_input := st.chat_input("Ask a question about your financial documents …"):
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Build filters
    filters: dict = {}
    if selected_company != "All":
        filters["company"] = selected_company
    if selected_fy != "All":
        filters["fiscal_year"] = selected_fy
    if selected_doc_type != "All":
        filters["doc_type"] = selected_doc_type

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking …"):
            result = _post(
                "/query",
                json={
                    "question": user_input,
                    "session_id": st.session_state.session_id,
                    "filters": filters,
                },
            )

        if result:
            answer_text = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])
            rewritten = result.get("rewritten_query", user_input)

            st.markdown(answer_text)

            if rewritten and rewritten != user_input:
                st.caption(f"_Query interpreted as: \"{rewritten}\"_")

            if sources:
                with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
                    for i, meta in enumerate(sources):
                        st.markdown(_format_source(meta, i + 1))
                        if i < len(sources) - 1:
                            st.divider()

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                    "original_question": user_input,
                    "rewritten_query": rewritten,
                }
            )
        else:
            error_msg = "Sorry, I couldn't get an answer. Please check that the API is running."
            st.warning(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
