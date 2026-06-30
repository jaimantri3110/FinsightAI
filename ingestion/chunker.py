"""
ingestion/chunker.py
--------------------
Splits parsed PDF pages into semantically meaningful chunks with metadata.

Chunking strategy:
1. Detect section headers using regex patterns common in financial documents,
   including ALL-CAPS lines, numbered sections, and Title Case + keyword lines.
2. Group pages into sections; prose and table text are tracked separately.
3. Prose chunks: sentence-aware splitting (NLTK sent_tokenize) with a 2-sentence
   overlap, capped at _MAX_TOKENS tokens (measured via tiktoken cl100k_base).
4. Table chunks: split by rows, keeping each chunk within _MAX_TOKENS; tagged
   with content_type='table' in metadata so retrievers can treat them differently.
5. Attach rich metadata to every chunk: company, fiscal_year, doc_type, section,
   page range, chunk_index (global document position), and content_type.
6. Use Gemini API for company name extraction and document type classification.
"""

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Optional

import nltk
import tiktoken

import llm

logger = logging.getLogger(__name__)

# ─── NLTK resource bootstrap ──────────────────────────────────────────────────

def _ensure_nltk_resources() -> None:
    """Download required NLTK data packages on first use (silent if present)."""
    for resource, package in [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)

_ensure_nltk_resources()

# ─── Tiktoken tokenizer (accurate token counting) ─────────────────────────────

_TIKTOKEN_ENC: Optional[tiktoken.Encoding] = None


def _get_tokenizer() -> tiktoken.Encoding:
    """Return the cl100k_base tiktoken encoding singleton."""
    global _TIKTOKEN_ENC
    if _TIKTOKEN_ENC is None:
        _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
    return _TIKTOKEN_ENC


def _count_tokens(text: str) -> int:
    """Return the exact token count for a text string via tiktoken.

    Args:
        text: Any string.

    Returns:
        Number of tokens when encoded with cl100k_base.
    """
    return len(_get_tokenizer().encode(text))


# ─── Header / section detection ───────────────────────────────────────────────

_FINANCIAL_KEYWORDS = re.compile(
    r"\b(profit|loss|balance sheet|revenue|income|management discussion|"
    r"notes to accounts|cash flow|segment|equity|liabilities|assets|"
    r"earnings|dividend|ebitda|consolidated|standalone|auditor|"
    r"chairman|director|governance|risk factors|outlook|performance|"
    r"highlights|financial results|operations|expenditure|borrowings)\b",
    re.IGNORECASE,
)

_ALL_CAPS_LINE = re.compile(r"^[A-Z][A-Z\s\d\-&(),./]{4,}$")
_SHORT_TITLE = re.compile(r"^.{1,79}$")
# Numbered sections: "1. Revenue", "2.1 Financial Highlights", "A. Overview"
_NUMBERED_SECTION = re.compile(r"^(\d{1,2}\.[\d.]*|[A-Z]\.)\s+[A-Z]")


def _is_section_header(line: str) -> bool:
    """Return True if a line looks like a financial-document section header.

    Detects:
    - ALL-CAPS lines longer than 4 chars.
    - Short Title-Case lines containing financial keywords.
    - Numbered sections (1., 2.1, A.) with a financial keyword.

    Args:
        line: A single stripped text line.

    Returns:
        True if the line matches header heuristics.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if _ALL_CAPS_LINE.match(stripped) and len(stripped) > 4:
        return True
    if _SHORT_TITLE.match(stripped) and _FINANCIAL_KEYWORDS.search(stripped):
        return True
    if _NUMBERED_SECTION.match(stripped) and _FINANCIAL_KEYWORDS.search(stripped):
        return True
    return False


# ─── Metadata extraction helpers ──────────────────────────────────────────────

_FISCAL_YEAR_PATTERNS = [
    re.compile(r"\bFY\s?(\d{2,4})\b", re.IGNORECASE),
    re.compile(r"\b(\d{4})-(\d{2,4})\b"),
    re.compile(r"\b(20\d{2})\b"),
]


def _extract_fiscal_year(text: str) -> str:
    """Attempt to extract fiscal year from text using regex patterns.

    Args:
        text: Document text (typically first few hundred chars).

    Returns:
        Fiscal year string or 'Unknown'.
    """
    for pattern in _FISCAL_YEAR_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return "Unknown"


def _extract_company_llm(text: str, fallback: str) -> str:
    """Use the LLM to extract the company name from the document opening text.

    Args:
        text: First ~500 characters of the document.
        fallback: Value to return if the API call fails.

    Returns:
        Company name string.
    """
    try:
        prompt = (
            "Extract only the company name from this text. "
            "Return one to three words only. "
            "If there is no company name, reply with exactly: unknown\n"
            f"Text: {text[:500]}"
        )
        company = llm.call_llm(prompt).split("\n")[0].strip()
        if (
            not company
            or len(company.split()) > 5
            or any(kw in company.lower() for kw in ("no company", "unknown", "not found", "there is", "cannot"))
        ):
            return fallback
        logger.debug("LLM company extraction: %s", company)
        return company
    except Exception as exc:
        logger.warning("Company extraction via LLM failed (%s); using fallback: %s", exc, fallback)
        return fallback


def _classify_doc_type_llm(text: str) -> str:
    """Use the LLM to classify the document type.

    Args:
        text: First ~1000 characters of the document.

    Returns:
        One of: annual_report, earnings_transcript, mf_factsheet,
                regulatory_filing, other.
    """
    valid_types = {
        "annual_report", "earnings_transcript", "mf_factsheet",
        "regulatory_filing", "other",
    }
    try:
        prompt = (
            "Classify this document. Return exactly one of: "
            "annual_report, earnings_transcript, mf_factsheet, "
            "regulatory_filing, other. "
            f"Text: {text[:1000]}"
        )
        doc_type = llm.call_llm(prompt).strip().lower().split()[0].rstrip(".,;")
        if doc_type in valid_types:
            logger.debug("LLM doc_type classification: %s", doc_type)
            return doc_type
        return "other"
    except Exception as exc:
        logger.warning("Doc type classification via LLM failed: %s", exc)
        return "other"


# ─── Chunk ID generation ──────────────────────────────────────────────────────

def _make_chunk_id(doc_name: str, section: str, page_start: int, chunk_index: int) -> str:
    """Generate a deterministic 12-character chunk ID using MD5.

    Args:
        doc_name: Document file name.
        section: Section header text.
        page_start: Starting page number.
        chunk_index: Global chunk index within the document.

    Returns:
        12-character hex string.
    """
    raw = f"{doc_name}_{section}_{page_start}_{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


# ─── Chunk factory helper ─────────────────────────────────────────────────────

def _make_chunk(
    text: str,
    doc_name: str,
    section: str,
    page_start: int,
    page_end: int,
    company: str,
    fiscal_year: str,
    doc_type: str,
    chunk_index: int,
    content_type: str = "text",
) -> dict:
    """Build a chunk dict with fully-populated metadata.

    Args:
        text: Chunk text content.
        doc_name: Document file name.
        section: Section header label.
        page_start: First page of this section.
        page_end: Last page of this section.
        company: Extracted company name.
        fiscal_year: Extracted fiscal year.
        doc_type: Classified document type.
        chunk_index: Global position of this chunk within the document.
        content_type: 'text' for prose, 'table' for table data.

    Returns:
        Chunk dict with 'text' and 'metadata' keys.
    """
    return {
        "text": text,
        "metadata": {
            "doc_name": doc_name,
            "company": company,
            "fiscal_year": fiscal_year,
            "doc_type": doc_type,
            "section": section,
            "page_start": page_start,
            "page_end": page_end,
            "chunk_index": chunk_index,
            "content_type": content_type,
            "chunk_id": _make_chunk_id(doc_name, section, page_start, chunk_index),
        },
    }


# ─── Core chunking parameters ─────────────────────────────────────────────────

_MAX_TOKENS = 400        # tiktoken tokens per chunk (fits bge-base-en-v1.5's 512-token limit)
_OVERLAP_SENTENCES = 2   # sentences carried from the previous chunk for context continuity


# ─── Prose chunking (sentence-aware) ─────────────────────────────────────────

def _chunk_text(
    text: str,
    doc_name: str,
    section: str,
    page_start: int,
    page_end: int,
    company: str,
    fiscal_year: str,
    doc_type: str,
    start_chunk_index: int = 0,
) -> list[dict]:
    """Split prose text into sentence-aware, token-bounded chunks with overlap.

    Sentences are kept whole so that each chunk represents a coherent thought,
    producing better embedding representations than word-boundary splits.

    Args:
        text: Full prose text of a section.
        doc_name: Document file name.
        section: Section header label.
        page_start: First page number of this section.
        page_end: Last page number of this section.
        company: Extracted company name.
        fiscal_year: Extracted fiscal year.
        doc_type: Classified document type.
        start_chunk_index: Starting global chunk index.

    Returns:
        List of chunk dicts with 'text' and 'metadata'.
    """
    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return []

    chunks: list[dict] = []
    chunk_index = start_chunk_index
    i = 0

    while i < len(sentences):
        window: list[str] = []
        token_count = 0
        j = i

        while j < len(sentences):
            sent_tokens = _count_tokens(sentences[j])
            # If adding this sentence would exceed the limit AND we already have
            # content, stop here. Always include at least one sentence.
            if token_count + sent_tokens > _MAX_TOKENS and window:
                break
            window.append(sentences[j])
            token_count += sent_tokens
            j += 1

        if not window:
            # Single sentence exceeds the token limit — force-include it alone.
            window = [sentences[i]]
            j = i + 1

        chunk_text = " ".join(window).strip()
        if chunk_text:
            chunks.append(
                _make_chunk(
                    chunk_text, doc_name, section,
                    page_start, page_end,
                    company, fiscal_year, doc_type,
                    chunk_index,
                )
            )
            chunk_index += 1

        # Overlap: step back OVERLAP_SENTENCES before the end of this window
        i = max(i + 1, j - _OVERLAP_SENTENCES)

    return chunks


# ─── Table chunking (row-aware) ───────────────────────────────────────────────

def _chunk_table_text(
    table_text: str,
    doc_name: str,
    section: str,
    page_start: int,
    page_end: int,
    company: str,
    fiscal_year: str,
    doc_type: str,
    start_chunk_index: int = 0,
) -> list[dict]:
    """Chunk table text while keeping rows intact.

    Each individual table is kept whole when it fits within _MAX_TOKENS.
    Oversized tables are split by row, never mid-row.  All chunks are tagged
    with content_type='table' so retrievers can distinguish numerical data
    from prose.

    Args:
        table_text: Raw table string(s) separated by double newlines.
        doc_name: Document file name.
        section: Section header label.
        page_start: First page of this section.
        page_end: Last page of this section.
        company: Extracted company name.
        fiscal_year: Extracted fiscal year.
        doc_type: Classified document type.
        start_chunk_index: Starting global chunk index.

    Returns:
        List of table chunk dicts tagged with content_type='table'.
    """
    tables = [t.strip() for t in table_text.split("\n\n") if t.strip()]
    chunks: list[dict] = []
    chunk_index = start_chunk_index

    for table in tables:
        if _count_tokens(table) <= _MAX_TOKENS:
            # Whole table fits — keep it as one chunk.
            chunks.append(
                _make_chunk(
                    table, doc_name, section,
                    page_start, page_end,
                    company, fiscal_year, doc_type,
                    chunk_index, content_type="table",
                )
            )
            chunk_index += 1
        else:
            # Table too large — split by rows, flush when limit approached.
            rows = table.splitlines()
            current_rows: list[str] = []
            current_tokens = 0

            for row in rows:
                row_tokens = _count_tokens(row)
                if current_tokens + row_tokens > _MAX_TOKENS and current_rows:
                    chunks.append(
                        _make_chunk(
                            "\n".join(current_rows), doc_name, section,
                            page_start, page_end,
                            company, fiscal_year, doc_type,
                            chunk_index, content_type="table",
                        )
                    )
                    chunk_index += 1
                    current_rows = [row]
                    current_tokens = row_tokens
                else:
                    current_rows.append(row)
                    current_tokens += row_tokens

            if current_rows:
                chunks.append(
                    _make_chunk(
                        "\n".join(current_rows), doc_name, section,
                        page_start, page_end,
                        company, fiscal_year, doc_type,
                        chunk_index, content_type="table",
                    )
                )
                chunk_index += 1

    return chunks


# ─── Public entry point ───────────────────────────────────────────────────────

def chunk_pages(
    pages: list[dict],
    doc_name: str,
    company: Optional[str] = None,
    fiscal_year: Optional[str] = None,
    doc_type: Optional[str] = None,
) -> list[dict]:
    """Convert page-level dicts into metadata-rich text chunks.

    Prose and table content are split into separate chunk streams:
    - Prose chunks use sentence-aware splitting with overlap.
    - Table chunks are split by rows and tagged content_type='table'.

    Args:
        pages: Output of pdf_parser.parse_pdf().
        doc_name: Base filename of the document (without path).
        company: Pre-supplied company name (skips Gemini call if provided).
        fiscal_year: Pre-supplied fiscal year (skips regex if provided).
        doc_type: Pre-supplied doc type (skips Gemini call if provided).

    Returns:
        List of chunk dicts, each containing 'text' and 'metadata'.
    """
    if not pages:
        logger.warning("chunk_pages received an empty pages list for %s", doc_name)
        return []

    full_text = "\n".join(p["raw_text"] for p in pages)
    first_500 = full_text[:500]
    first_1000 = full_text[:1000]

    resolved_company = company or _extract_company_llm(first_500, fallback=doc_name.rsplit(".", 1)[0])
    resolved_fy = fiscal_year or _extract_fiscal_year(first_1000)
    resolved_doc_type = doc_type or _classify_doc_type_llm(first_1000)

    logger.info(
        "Chunking %s | company=%s | fy=%s | type=%s",
        doc_name, resolved_company, resolved_fy, resolved_doc_type,
    )

    # ── Section-based grouping ────────────────────────────────────────────────
    # Prose lines and table strings are tracked in separate accumulators so
    # they can be chunked independently later.
    sections: list[dict] = []
    current_section = "Introduction"
    current_page_start = pages[0]["page_number"]
    current_page_end = pages[0]["page_number"]
    current_lines: list[str] = []
    current_table_parts: list[str] = []

    def _flush_section() -> None:
        """Flush accumulated prose and table text into the sections list."""
        nonlocal current_lines, current_table_parts
        prose = " ".join(current_lines).strip()
        tables = "\n\n".join(current_table_parts)
        if prose or tables:
            sections.append(
                {
                    "header": current_section,
                    "page_start": current_page_start,
                    "page_end": current_page_end,
                    "text": prose,
                    "tables_text": tables,
                }
            )
        current_lines = []
        current_table_parts = []

    for page in pages:
        page_text = page["raw_text"]
        tables_text = page.get("tables_text", "")

        # Detect headers and accumulate prose lines from the text body only.
        for line in page_text.splitlines():
            if _is_section_header(line):
                _flush_section()
                current_section = line.strip()
                current_page_start = page["page_number"]
            else:
                current_lines.append(line)
            current_page_end = page["page_number"]

        # Collect table text separately — not mixed into prose lines.
        if tables_text:
            current_table_parts.append(tables_text)

    _flush_section()  # flush the final section

    # ── Produce chunks for each section ──────────────────────────────────────
    all_chunks: list[dict] = []

    for section in sections:
        if section["text"]:
            prose_chunks = _chunk_text(
                text=section["text"],
                doc_name=doc_name,
                section=section["header"],
                page_start=section["page_start"],
                page_end=section["page_end"],
                company=resolved_company,
                fiscal_year=resolved_fy,
                doc_type=resolved_doc_type,
                start_chunk_index=len(all_chunks),
            )
            all_chunks.extend(prose_chunks)

        if section["tables_text"]:
            table_chunks = _chunk_table_text(
                table_text=section["tables_text"],
                doc_name=doc_name,
                section=section["header"],
                page_start=section["page_start"],
                page_end=section["page_end"],
                company=resolved_company,
                fiscal_year=resolved_fy,
                doc_type=resolved_doc_type,
                start_chunk_index=len(all_chunks),
            )
            all_chunks.extend(table_chunks)

    logger.info("Produced %d chunks from %s", len(all_chunks), doc_name)
    return all_chunks
