"""
chain/rewriter.py
-----------------
Rewrites the user's latest question into a self-contained standalone question
by resolving co-references using the conversation history.

Example:
    History : "What is the revenue of Infosys?"  /  "It was ₹146B"
    Question : "How does that compare to TCS?"
    Rewritten: "How does Infosys's revenue of ₹146B compare to TCS's revenue?"

If there is no conversation history the original question is returned unchanged,
avoiding an unnecessary API call.
"""

import logging

import llm

logger = logging.getLogger(__name__)


def _format_history(history: list[dict]) -> str:
    """Format the conversation history as a plain-text dialogue string.

    Args:
        history: List of turn dicts, each with 'role' and 'content' keys.

    Returns:
        Formatted multi-line string.
    """
    lines = []
    for turn in history:
        role = turn.get("role", "user").capitalize()
        content = turn.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def rewrite_query(
    conversation_history: list[dict],
    current_question: str,
) -> str:
    """Rewrite the current question as a complete standalone question.

    If the conversation history is empty, the original question is returned
    immediately without calling the LLM API.

    Args:
        conversation_history: List of previous turns
            [{"role": "user"|"assistant", "content": "..."}].
        current_question: The latest question from the user.

    Returns:
        A standalone rewritten question string.
    """
    if not conversation_history:
        logger.debug("No history; returning original question unchanged.")
        return current_question

    history_text = _format_history(conversation_history)
    prompt = (
        f"Given this conversation:\n{history_text}\n\n"
        "Rewrite the latest question as a complete standalone question. "
        "Return ONLY the rewritten question, nothing else.\n\n"
        f"Question: {current_question}"
    )

    try:
        rewritten = llm.call_llm(prompt)
        if not rewritten:
            logger.warning("LLM returned empty rewrite; using original question.")
            return current_question
        logger.debug("Rewritten query: %s", rewritten)
        return rewritten
    except Exception as exc:
        logger.warning("Query rewrite via LLM failed (%s); using original question.", exc)
        return current_question
