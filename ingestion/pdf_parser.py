"""
ingestion/pdf_parser.py
-----------------------
Extracts text and tables from PDF files page by page.

Strategy (hybrid):
    1. Always try pdfplumber first — fast, accurate for text-based PDFs.
    2. Count sparse pages (< MIN_CHARS_PER_PAGE characters after extraction).
    3. If more than OCR_THRESHOLD fraction of pages are sparse, the document is
       likely scanned — re-parse the whole file with Docling OCR.
    4. If only a minority of pages are sparse (mixed PDF), run Docling once and
       swap Docling results in for just those sparse pages.

This means text-based PDFs incur zero OCR overhead, while scanned and
mixed documents are handled transparently.
"""

import logging
from collections import Counter
from typing import Any

import pdfplumber

logger = logging.getLogger(__name__)

_MIN_CHARS_PER_PAGE = 50   # pages below this char count are considered sparse/scanned
_OCR_THRESHOLD = 0.5       # if more than this fraction of pages are sparse, use full OCR


# ─── pdfplumber parser ────────────────────────────────────────────────────────

def _table_to_string(table: list[list[Any]]) -> str:
    """Convert a pdfplumber table (list of rows) to a readable string.

    Args:
        table: A list of rows, where each row is a list of cell values.

    Returns:
        A formatted string representation of the table.
    """
    if not table:
        return ""
    rows = []
    for row in table:
        cleaned = [str(cell).strip() if cell is not None else "" for cell in row]
        rows.append(" | ".join(cleaned))
    return "\n".join(rows)


def _detect_repeated_lines(pages_text: list[str], threshold: int = 3) -> set[str]:
    """Find lines that appear identically across multiple pages (headers/footers).

    Args:
        pages_text: List of raw page text strings.
        threshold: Minimum number of pages a line must appear on to be considered repeated.

    Returns:
        A set of line strings to be treated as headers/footers and stripped.
    """
    line_counter: Counter = Counter()
    for text in pages_text:
        seen_on_page: set[str] = set()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and stripped not in seen_on_page:
                line_counter[stripped] += 1
                seen_on_page.add(stripped)
    return {line for line, count in line_counter.items() if count >= threshold}


def _parse_with_pdfplumber(file_path: str) -> list[dict]:
    """Extract text and tables from a PDF using pdfplumber.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of page dicts with keys: page_number, raw_text, tables_text.

    Raises:
        ValueError: If the file cannot be opened as a PDF.
    """
    raw_pages_text: list[str] = []

    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                raw_pages_text.append(page.extract_text() or "")
    except Exception as exc:
        logger.error("Failed to open PDF %s: %s", file_path, exc)
        raise ValueError(f"Cannot parse PDF: {file_path}") from exc

    repeated_lines = _detect_repeated_lines(raw_pages_text, threshold=3)
    logger.debug("Detected %d repeated header/footer lines.", len(repeated_lines))

    pages: list[dict] = []
    with pdfplumber.open(file_path) as pdf:
        for page_index, page in enumerate(pdf.pages):
            page_number = page_index + 1
            raw_text = raw_pages_text[page_index]
            clean_text = "\n".join(
                line for line in raw_text.splitlines()
                if line.strip() not in repeated_lines
            ).strip()

            tables_text_parts: list[str] = []
            try:
                for table in (page.extract_tables() or []):
                    table_str = _table_to_string(table)
                    if table_str:
                        tables_text_parts.append(table_str)
            except Exception as exc:
                logger.warning("Table extraction failed on page %d: %s", page_number, exc)

            pages.append({
                "page_number": page_number,
                "raw_text": clean_text,
                "tables_text": "\n\n".join(tables_text_parts),
            })

    return pages


# ─── Docling OCR parser ───────────────────────────────────────────────────────

def _parse_with_docling(file_path: str) -> list[dict]:
    """Parse a PDF using Docling — handles scanned and image-heavy documents.

    Docling runs layout analysis and OCR on each page, then returns per-page
    text and markdown tables. Table items are identified by type name so the
    check remains stable across minor Docling API changes.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of page dicts with keys: page_number, raw_text, tables_text.

    Raises:
        RuntimeError: If docling is not installed.
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        raise RuntimeError(
            "docling is not installed. Run: pip install docling"
        )

    logger.info("Running Docling OCR on: %s", file_path)
    converter = DocumentConverter()
    result = converter.convert(file_path)
    doc = result.document

    page_texts: dict[int, list[str]] = {}
    page_tables: dict[int, list[str]] = {}

    for item, _ in doc.iterate_items():
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        page_no = prov[0].page_no

        if type(item).__name__ == "TableItem":
            try:
                md_table = item.export_to_markdown()
                if md_table and md_table.strip():
                    page_tables.setdefault(page_no, []).append(md_table.strip())
            except Exception as exc:
                logger.warning("Docling table export failed on page %d: %s", page_no, exc)
        else:
            text = getattr(item, "text", None)
            if text and text.strip():
                page_texts.setdefault(page_no, []).append(text.strip())

    all_page_nos = sorted(set(page_texts) | set(page_tables))
    if not all_page_nos:
        logger.warning("Docling extracted no content from %s", file_path)
        return []

    pages = []
    for page_no in range(1, max(all_page_nos) + 1):
        pages.append({
            "page_number": page_no,
            "raw_text": "\n".join(page_texts.get(page_no, [])),
            "tables_text": "\n\n".join(page_tables.get(page_no, [])),
        })

    logger.info("Docling extracted %d pages from %s", len(pages), file_path)
    return pages


# ─── Hybrid entry point ───────────────────────────────────────────────────────

def parse_pdf(file_path: str) -> list[dict]:
    """Parse a PDF file and return a list of page-level dicts.

    Uses pdfplumber for text-based PDFs (fast path). Falls back to Docling OCR
    for scanned or image-heavy pages. Mixed PDFs (some scanned, some text) are
    handled by merging results from both parsers.

    Each returned dict contains:
        - page_number (int): 1-based page index.
        - raw_text (str): Cleaned text extracted from the page.
        - tables_text (str): Tables on the page as readable strings.

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        List of page dicts, one per page.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the file cannot be opened as a PDF.
    """
    logger.info("Parsing PDF: %s", file_path)

    # ── Step 1: pdfplumber pass ───────────────────────────────────────────────
    pages = _parse_with_pdfplumber(file_path)
    if not pages:
        return pages

    # ── Step 2: Assess text yield per page ───────────────────────────────────
    char_counts = [len(p["raw_text"]) + len(p["tables_text"]) for p in pages]
    sparse_indices = [i for i, c in enumerate(char_counts) if c < _MIN_CHARS_PER_PAGE]
    sparse_fraction = len(sparse_indices) / len(pages)

    if not sparse_indices:
        logger.info("Parsed %d pages from %s (pdfplumber, no OCR needed).", len(pages), file_path)
        return pages

    logger.info(
        "%d/%d pages are sparse (%.0f%%) — triggering Docling OCR.",
        len(sparse_indices), len(pages), sparse_fraction * 100,
    )

    # ── Step 3: Run Docling OCR ───────────────────────────────────────────────
    try:
        docling_pages = _parse_with_docling(file_path)
    except Exception as exc:
        logger.error("Docling OCR failed, returning pdfplumber results: %s", exc)
        return pages

    docling_by_page = {p["page_number"]: p for p in docling_pages}

    # ── Step 4: Merge — replace sparse pdfplumber pages with Docling results ──
    for i in sparse_indices:
        page_no = pages[i]["page_number"]
        docling_result = docling_by_page.get(page_no)
        if docling_result:
            pages[i] = docling_result

    logger.info("Parsed %d pages from %s (hybrid: pdfplumber + Docling OCR).", len(pages), file_path)
    return pages
