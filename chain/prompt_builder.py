"""
chain/prompt_builder.py
-----------------------
Assembles the final prompt that is sent to the Gemini LLM.

Prompt structure (four clearly-labelled sections):
1. SYSTEM  — financial analyst persona and citation instructions.
2. CONTEXT — retrieved chunks, each labelled with source metadata.
3. CONVERSATION HISTORY — last N turns (max 6) for multi-turn coherence.
4. CURRENT QUESTION — the (optionally rewritten) user query.

The prompt instructs the model to answer *only* from the provided context
and to cite sources in the format [doc_name, section, page].
"""

import logging

logger = logging.getLogger(__name__)

_MAX_HISTORY_TURNS = 6  # Include only the most recent N turns to cap prompt size

_SYSTEM_PROMPT = """You are FinSight AI, an expert document analysis assistant specialising in financial documents.
Your task is to answer the user's question using the information provided in the CONTEXT section below.

Rules you must follow:
1. For factual questions (numbers, names, dates, figures), base your answer strictly on the provided context.
   Do not invent or extrapolate specific facts not present in the context.
2. Always cite your sources using the format: [doc_name, section, page].
   Example: [Infosys_AR2024.pdf, Management Discussion, Page 42]
3. For descriptive or meta questions (e.g. "what is this about?", "is this related to X?"),
   characterise the document based on what you observe in the context — even if the answer is "No".
4. Only respond with "I don't have enough information in the provided documents." when the context
   is completely empty or entirely unrelated to the question and no reasonable inference is possible.
5. When referencing numbers, quote them exactly as they appear in the source.
6. Be concise and professional."""


def _format_chunk(chunk: dict, index: int) -> str:
    """Format a single retrieved chunk into a labelled source block.

    Args:
        chunk: Result dict from hybrid_search with 'text' and 'metadata'.
        index: 1-based source index (used for visual separation).

    Returns:
        Formatted source block string.
    """
    meta = chunk.get("metadata", {})
    doc_name = meta.get("doc_name", "Unknown Document")
    company = meta.get("company", "")
    section = meta.get("section", "General")
    page_start = meta.get("page_start", "?")
    page_end = meta.get("page_end", page_start)

    page_str = str(page_start)
    if page_end and page_end != page_start:
        page_str = f"{page_start}–{page_end}"

    header = f"--- Source {index}: {doc_name} | {company} | {section} | Page {page_str} ---"
    return f"{header}\n{chunk.get('text', '').strip()}"


def _format_history(history: list[dict], max_turns: int = _MAX_HISTORY_TURNS) -> str:
    """Format the last N turns of conversation history.

    Args:
        history: Full list of conversation turns.
        max_turns: How many of the most recent turns to include.

    Returns:
        Formatted string, or empty string if history is empty.
    """
    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        role = turn.get("role", "user").capitalize()
        content = turn.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_prompt(
    query: str,
    chunks: list[dict],
    conversation_history: list[dict],
) -> str:
    """Assemble the complete prompt string for the Gemini LLM.

    Args:
        query: The (optionally rewritten) user question.
        chunks: Retrieved context chunks from hybrid_search.
        conversation_history: Previous turns in this session.

    Returns:
        Full prompt string ready for submission to the LLM.
    """
    sections: list[str] = []

    # ── Section 1: System persona ─────────────────────────────────────────────
    sections.append(f"[SYSTEM]\n{_SYSTEM_PROMPT}")

    # ── Section 2: Retrieved context ──────────────────────────────────────────
    if chunks:
        context_blocks = [_format_chunk(c, i + 1) for i, c in enumerate(chunks)]
        context_text = "\n\n".join(context_blocks)
        sections.append(f"[CONTEXT]\n{context_text}")
    else:
        sections.append("[CONTEXT]\nNo relevant context found in the uploaded documents.")

    # ── Section 3: Conversation history (optional) ────────────────────────────
    if conversation_history:
        history_text = _format_history(conversation_history)
        sections.append(f"[CONVERSATION HISTORY]\n{history_text}")

    # ── Section 4: Current question ───────────────────────────────────────────
    sections.append(f"[CURRENT QUESTION]\n{query}")

    prompt = "\n\n".join(sections)
    logger.debug(
        "Prompt built: %d context chunks, %d history turns, prompt length=%d chars",
        len(chunks),
        len(conversation_history),
        len(prompt),
    )
    return prompt
