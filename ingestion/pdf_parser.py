"""
ingestion/pdf_parser.py
-----------------------
Extracts text and tables from PDF files page by page using pdfplumber.

Responsibilities:
- Extract raw text from each page
- Extract and stringify tables from each page
- Strip repeated headers/footers (lines appearing identically on 3+ pages)
- Return a list of page dicts ready for downstream chunking
"""

import logging
from collections import Counter
from typing import Any

import pdfplumber

logger = logging.getLogger(__name__)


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
        # Use a set per page so the same line on one page only counts once
        seen_on_page = set()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and stripped not in seen_on_page:
                line_counter[stripped] += 1
                seen_on_page.add(stripped)
    return {line for line, count in line_counter.items() if count >= threshold}


def parse_pdf(file_path: str) -> list[dict]:
    """Parse a PDF file and return a list of page-level dicts.

    Each dict contains:
        - page_number (int): 1-based page index
        - raw_text (str): Cleaned text extracted from the page
        - tables_text (str): All tables on the page converted to readable strings

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        List of page dicts, one per page.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the file cannot be opened as a PDF.
    """
    logger.info("Parsing PDF: %s", file_path)

    raw_pages_text: list[str] = []

    # First pass: collect raw text from every page (needed to detect repeated lines)
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                raw_pages_text.append(text)
    except Exception as exc:
        logger.error("Failed to open PDF %s: %s", file_path, exc)
        raise ValueError(f"Cannot parse PDF: {file_path}") from exc

    repeated_lines = _detect_repeated_lines(raw_pages_text, threshold=3)
    logger.debug("Detected %d repeated header/footer lines", len(repeated_lines))

    pages: list[dict] = []

    # Second pass: extract tables and strip repeated lines
    with pdfplumber.open(file_path) as pdf:
        for page_index, page in enumerate(pdf.pages):
            page_number = page_index + 1

            # ---- Text extraction ----
            raw_text = raw_pages_text[page_index]
            cleaned_lines = [
                line
                for line in raw_text.splitlines()
                if line.strip() not in repeated_lines
            ]
            clean_text = "\n".join(cleaned_lines).strip()

            # ---- Table extraction ----
            tables_text_parts: list[str] = []
            try:
                tables = page.extract_tables()
                for table in (tables or []):
                    table_str = _table_to_string(table)
                    if table_str:
                        tables_text_parts.append(table_str)
            except Exception as exc:
                logger.warning("Table extraction failed on page %d: %s", page_number, exc)

            tables_text = "\n\n".join(tables_text_parts)

            pages.append(
                {
                    "page_number": page_number,
                    "raw_text": clean_text,
                    "tables_text": tables_text,
                }
            )

    logger.info("Parsed %d pages from %s", len(pages), file_path)
    return pages
