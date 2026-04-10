"""
eval/evaluate.py
----------------
Evaluate the FinSight AI RAG pipeline using the RAGAS framework.

For each question in test_set.json:
    1. Call the /query API endpoint.
    2. Collect the answer and source contexts.
    3. Compute RAGAS metrics: faithfulness and answer_relevancy.
    4. Print a results table and save to eval/results.json.

Usage:
    python eval/evaluate.py
    python eval/evaluate.py --session-id my-eval-session
    python eval/evaluate.py --api-url http://localhost:8000

Requirements:
    - The FastAPI server must be running.
    - At least one document must be ingested.
    - GEMINI_API_KEY must be set (used internally by the RAG pipeline).
"""

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

import httpx
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("finsight.eval")

_BASE_DIR = Path(__file__).resolve().parent
_TEST_SET_PATH = _BASE_DIR / "test_set.json"
_RESULTS_PATH = _BASE_DIR / "results.json"


def load_test_set() -> list[dict]:
    """Load the QA test set from test_set.json.

    Returns:
        List of test case dicts with 'question', 'ground_truth', 'doc_hint'.

    Raises:
        FileNotFoundError: If test_set.json does not exist.
    """
    if not _TEST_SET_PATH.exists():
        raise FileNotFoundError(f"Test set not found at {_TEST_SET_PATH}")
    with open(_TEST_SET_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def query_api(
    question: str,
    session_id: str,
    api_url: str,
    filters: dict | None = None,
) -> dict:
    """Call the /query endpoint and return the response dict.

    Args:
        question: The question to ask.
        session_id: Conversation session ID.
        api_url: Base URL of the FastAPI server.
        filters: Optional metadata filters.

    Returns:
        API response dict with 'answer' and 'sources'.
    """
    payload = {
        "question": question,
        "session_id": session_id,
        "filters": filters or {},
    }
    try:
        resp = httpx.post(f"{api_url}/query", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        logger.error("Cannot connect to API at %s. Is the server running?", api_url)
        return {"answer": "", "sources": []}
    except Exception as exc:
        logger.error("API call failed: %s", exc)
        return {"answer": "", "sources": []}


def run_evaluation(session_id: str, api_url: str) -> None:
    """Run RAGAS evaluation over the full test set and save results.

    Args:
        session_id: Session ID to use for all evaluation queries.
        api_url: Base URL of the FastAPI server.
    """
    test_cases = load_test_set()
    logger.info("Loaded %d test cases from %s", len(test_cases), _TEST_SET_PATH)

    # Collect predictions
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []

    for i, case in enumerate(test_cases):
        question = case["question"]
        ground_truth = case.get("ground_truth", "")
        logger.info("[%d/%d] Querying: %s", i + 1, len(test_cases), question[:80])

        result = query_api(question, session_id, api_url)
        answer = result.get("answer", "")
        sources = result.get("sources", [])

        # Extract context texts from source metadata (we only have metadata, not raw text here)
        # Build context strings from metadata for RAGAS
        context_texts = []
        for src in sources:
            doc_name = src.get("doc_name", "")
            section = src.get("section", "")
            page = src.get("page_start", "")
            context_texts.append(f"[{doc_name} | {section} | Page {page}]")

        questions.append(question)
        answers.append(answer)
        contexts.append(context_texts if context_texts else ["No context retrieved."])
        ground_truths.append(ground_truth)

        logger.info("  Answer (first 120 chars): %s", answer[:120])

    # Build RAGAS Dataset
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data)

    logger.info("Running RAGAS evaluation …")
    try:
        ragas_result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
        )
    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        logger.info("Saving raw predictions to %s anyway.", _RESULTS_PATH)
        raw = [
            {
                "question": q,
                "answer": a,
                "ground_truth": g,
                "contexts": c,
            }
            for q, a, g, c in zip(questions, answers, ground_truths, contexts)
        ]
        with open(_RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=2, ensure_ascii=False)
        return

    # ── Print results table ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RAGAS Evaluation Results")
    print("=" * 60)
    results_df = ragas_result.to_pandas()
    print(results_df[["question", "faithfulness", "answer_relevancy"]].to_string(index=False))
    print("=" * 60)

    avg_faithfulness = results_df["faithfulness"].mean()
    avg_relevancy = results_df["answer_relevancy"].mean()
    print(f"\nAverage Faithfulness   : {avg_faithfulness:.4f}")
    print(f"Average Answer Relevancy: {avg_relevancy:.4f}")
    print("=" * 60 + "\n")

    # ── Save results ──────────────────────────────────────────────────────────
    summary = {
        "metrics_summary": {
            "avg_faithfulness": avg_faithfulness,
            "avg_answer_relevancy": avg_relevancy,
        },
        "per_question": results_df.to_dict(orient="records"),
    }
    with open(_RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)

    logger.info("Results saved to %s", _RESULTS_PATH)


def main() -> None:
    """CLI entry point for the evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate FinSight AI with RAGAS")
    parser.add_argument(
        "--session-id",
        default=str(uuid.uuid4()),
        help="Session ID to use for evaluation queries (default: random UUID)",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of the FastAPI server (default: http://localhost:8000)",
    )
    args = parser.parse_args()

    logger.info("Starting evaluation | session_id=%s | api_url=%s", args.session_id, args.api_url)
    run_evaluation(session_id=args.session_id, api_url=args.api_url)


if __name__ == "__main__":
    main()
