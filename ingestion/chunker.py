"""
ingestion/chunker.py
--------------------
Splits parsed PDF pages into semantically meaningful chunks with metadata.

Chunking strategy:
1. Detect section headers using regex patterns common in financial documents.
2. Group pages into sections; each section is chunked to ~500 tokens max.
3. Apply a 50-word overlap between consecutive chunks within the same section.
4. Attach rich metadata to every chunk (company, fiscal year, doc type, etc.).
5. Use Gemini API for company name extraction and document type classification.
"""

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Optional

import llm

logger = logging.getLogger(__name__)


# ─── Header / section detection ───────────────────────────────────────────────

_FINANCIAL_KEYWORDS = re.compile(
    r"\b(profit|loss|balance sheet|revenue|income|management discussion|"
    r"notes to accounts|cash flow|segment|equity|liabilities|assets|"
    r"earnings|dividend|ebitda|consolidated|standalone|auditor|"
    r"chairman|director|governance|risk factors|outlook|performance)\b",
    re.IGNORECASE,
)

_ALL_CAPS_LINE = re.compile(r"^[A-Z][A-Z\s\d\-&(),./]{4,}$")
_SHORT_TITLE = re.compile(r"^.{1,59}$")


def _is_section_header(line: str) -> bool:
    """Return True if a line looks like a financial-document section header.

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
        # Reject verbose non-answers: too many words or contains negation phrases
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


# ─── Token estimation ─────────────────────────────────────────────────────────

def _word_count_to_tokens(words: list[str]) -> int:
    """Estimate token count from words (approximation: tokens ≈ words * 1.3).

    Args:
        words: List of word strings.

    Returns:
        Estimated token count.
    """
    return int(len(words) * 1.3)


# ─── Chunk ID generation ──────────────────────────────────────────────────────

def _make_chunk_id(doc_name: str, section: str, page_start: int, chunk_index: int) -> str:
    """Generate a deterministic 12-character chunk ID using MD5.

    Args:
        doc_name: Document file name.
        section: Section header text.
        page_start: Starting page number.
        chunk_index: Index of the chunk within the section.

    Returns:
        12-character hex string.
    """
    raw = f"{doc_name}_{section}_{page_start}_{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


# ─── Core chunking ────────────────────────────────────────────────────────────

_MAX_TOKENS = 500
_OVERLAP_WORDS = 50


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
    """Split a section's text into token-bounded chunks with overlap.

    Args:
        text: Full text of the section.
        doc_name: Document file name (used for metadata).
        section: Section header label.
        page_start: First page number of this section.
        page_end: Last page number of this section.
        company: Extracted company name.
        fiscal_year: Extracted fiscal year.
        doc_type: Classified document type.
        start_chunk_index: Starting index for chunk IDs.

    Returns:
        List of chunk dicts with text and metadata.
    """
    words = text.split()
    chunks: list[dict] = []
    chunk_index = start_chunk_index
    prev_tail: list[str] = []

    i = 0
    while i < len(words):
        window: list[str] = prev_tail[:]
        while i < len(words) and _word_count_to_tokens(window) < _MAX_TOKENS:
            window.append(words[i])
            i += 1

        chunk_text = " ".join(window).strip()
        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        "doc_name": doc_name,
                        "company": company,
                        "fiscal_year": fiscal_year,
                        "doc_type": doc_type,
                        "section": section,
                        "page_start": page_start,
                        "page_end": page_end,
                        "chunk_id": _make_chunk_id(doc_name, section, page_start, chunk_index),
                    },
                }
            )
            chunk_index += 1

        # Carry last OVERLAP_WORDS words as the tail for the next chunk
        prev_tail = window[-_OVERLAP_WORDS:] if len(window) > _OVERLAP_WORDS else window[:]

    return chunks


def chunk_pages(
    pages: list[dict],
    doc_name: str,
    company: Optional[str] = None,
    fiscal_year: Optional[str] = None,
    doc_type: Optional[str] = None,
) -> list[dict]:
    """Convert page-level dicts into metadata-rich text chunks.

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

    # Gather full document text for metadata extraction
    full_text = "\n".join(p["raw_text"] for p in pages)
    first_500 = full_text[:500]
    first_1000 = full_text[:1000]

    # Extract metadata (use provided values or auto-detect)
    resolved_company = company or _extract_company_llm(first_500, fallback=doc_name.rsplit(".", 1)[0])
    resolved_fy = fiscal_year or _extract_fiscal_year(first_1000)
    resolved_doc_type = doc_type or _classify_doc_type_llm(first_1000)

    logger.info(
        "Chunking %s | company=%s | fy=%s | type=%s",
        doc_name, resolved_company, resolved_fy, resolved_doc_type,
    )

    # ── Section-based grouping ────────────────────────────────────────────────
    sections: list[dict] = []  # {header, page_start, page_end, text}
    current_section = "Introduction"
    current_page_start = pages[0]["page_number"]
    current_lines: list[str] = []
    current_page_end = pages[0]["page_number"]

    def _flush_section():
        """Flush accumulated lines into the sections list and reset state."""
        nonlocal current_lines
        text = " ".join(current_lines).strip()
        if text:
            sections.append(
                {
                    "header": current_section,
                    "page_start": current_page_start,
                    "page_end": current_page_end,
                    "text": text,
                }
            )
        current_lines = []

    for page in pages:
        page_text = page["raw_text"]
        tables_text = page.get("tables_text", "")
        combined = page_text
        if tables_text:
            combined += "\n" + tables_text

        for line in combined.splitlines():
            if _is_section_header(line):
                _flush_section()
                current_section = line.strip()
                current_page_start = page["page_number"]
            else:
                current_lines.append(line)
            current_page_end = page["page_number"]

    _flush_section()  # flush the last section

    # ── Produce chunks for each section ──────────────────────────────────────
    all_chunks: list[dict] = []
    for section in sections:
        new_chunks = _chunk_text(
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
        all_chunks.extend(new_chunks)

    logger.info("Produced %d chunks from %s", len(all_chunks), doc_name)
    return all_chunks
