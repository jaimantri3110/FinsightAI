"""
llm.py
------
Shared OpenRouter LLM client used across the entire FinSight AI pipeline.

All Gemini calls (chunker metadata extraction, query rewriting, RAG answering)
route through the single `call_llm()` function here.

OpenRouter exposes an OpenAI-compatible chat completions endpoint, so we use
the `openai` SDK pointed at https://openrouter.ai/api/v1.

Model used: google/gemini-2.0-flash-001  (free tier on OpenRouter)
Change OPENROUTER_MODEL to switch models without touching any other file.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Load .env from project root — works regardless of CWD or subprocess env
_ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_FILE, override=True)

logger = logging.getLogger(__name__)

OPENROUTER_MODEL = "google/gemini-2.0-flash-001"
_BASE_URL = "https://openrouter.ai/api/v1"
_APP_TITLE = "FinSight AI"


def _get_api_key() -> str:
    """Read OPENROUTER_API_KEY from environment or directly from the .env file.

    Returns:
        API key string.

    Raises:
        EnvironmentError: If the key cannot be found anywhere.
    """
    key = os.getenv("OPENROUTER_API_KEY")
    if key and key != "your_openrouter_api_key_here":
        return key
    # Fallback: read .env file directly (handles Windows subprocess env issues)
    if _ENV_FILE.exists():
        for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip()
                if key and key != "your_openrouter_api_key_here":
                    os.environ["OPENROUTER_API_KEY"] = key
                    return key
    raise EnvironmentError(
        f"OPENROUTER_API_KEY not found or not set in {_ENV_FILE}"
    )


def call_llm(prompt: str, temperature: float = 0.2) -> str:
    """Send a prompt to the LLM via OpenRouter and return the response text.

    Uses the OpenAI-compatible chat completions endpoint. The prompt is sent
    as a single user message.

    Args:
        prompt: The full prompt string to send to the model.
        temperature: Sampling temperature (default 0.2 for factual tasks).

    Returns:
        The model's response text.

    Raises:
        RuntimeError: If the API call fails (caller should catch and handle).
    """
    client = OpenAI(
        api_key=_get_api_key(),
        base_url=_BASE_URL,
        default_headers={"X-Title": _APP_TITLE},
    )
    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    text = response.choices[0].message.content or ""
    logger.debug("LLM response (%d chars): %.120s", len(text), text)
    return text.strip()
