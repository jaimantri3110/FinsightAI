"""
llm.py
------
Shared OpenRouter LLM client used across the entire FinSight AI pipeline.

All LLM calls (chunker metadata extraction, query rewriting, RAG answering)
route through the single `call_llm()` function here.

OpenRouter exposes an OpenAI-compatible chat completions endpoint, so we use
the `openai` SDK pointed at https://openrouter.ai/api/v1.

Model used: google/gemma-4-31b-it:free  (free tier on OpenRouter)
Change OPENROUTER_MODEL to switch models without touching any other file.
"""

import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

# Load .env from project root — works regardless of CWD or subprocess env
_ENV_FILE = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_FILE, override=True)

logger = logging.getLogger(__name__)

OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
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


_MAX_RETRIES = 4
_RETRY_BASE_DELAY = 15  # seconds; free-tier rate limits typically reset in ~30s


def call_llm(prompt: str, temperature: float = 0.2) -> str:
    """Send a prompt to the LLM via OpenRouter and return the response text.

    Retries up to _MAX_RETRIES times on 429 rate-limit errors, with
    exponential backoff. Free-tier models are rate-limited per minute.

    Args:
        prompt: The full prompt string to send to the model.
        temperature: Sampling temperature (default 0.2 for factual tasks).

    Returns:
        The model's response text.

    Raises:
        RuntimeError: If the API call fails after all retries.
    """
    client = OpenAI(
        api_key=_get_api_key(),
        base_url=_BASE_URL,
        default_headers={"X-Title": _APP_TITLE},
    )
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=OPENROUTER_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            # Guard against malformed responses where choices is None or empty.
            if not response.choices:
                logger.warning("LLM returned a response with no choices (attempt %d/%d).", attempt + 1, _MAX_RETRIES)
                return ""
            content = response.choices[0].message.content
            if content is None:
                logger.warning("LLM returned null content in choices[0] (attempt %d/%d).", attempt + 1, _MAX_RETRIES)
                return ""
            logger.debug("LLM response (%d chars): %.120s", len(content), content)
            return content.strip()
        except RateLimitError as exc:
            last_exc = exc
            delay = _RETRY_BASE_DELAY * (2 ** attempt)
            logger.warning("Rate limited (attempt %d/%d). Retrying in %ds…", attempt + 1, _MAX_RETRIES, delay)
            time.sleep(delay)
        except (APIConnectionError, APIStatusError) as exc:
            last_exc = exc
            delay = 5 * (2 ** attempt)
            logger.warning("API error (attempt %d/%d): %s. Retrying in %ds…", attempt + 1, _MAX_RETRIES, exc, delay)
            if attempt < _MAX_RETRIES - 1:
                time.sleep(delay)
    raise RuntimeError(f"LLM call failed after {_MAX_RETRIES} retries: {last_exc}") from last_exc
