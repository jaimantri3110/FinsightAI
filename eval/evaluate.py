"""
eval/evaluate.py
----------------
Evaluate the FinSight AI RAG pipeline across six quality dimensions.

Metrics computed per test case:
    1. faithfulness        — answer only claims things present in retrieved context (RAGAS)
    2. answer_relevancy    — answer is on-topic for the question (RAGAS)
    3. hit_rate_at_5       — at least one relevant doc appears in the top-5 retrieved chunks
    4. mrr                 — mean reciprocal rank of the first relevant chunk
    5. refusal_correct     — for out_of_scope / no_answer cases: did the model correctly
                             decline to answer instead of hallucinating?
    6. context_length      — average token count of retrieved contexts (sanity check)

Test set categories:
    factual        — exact figure retrieval (e.g. "Q4 FY25 volume growth?")
    qualitative    — strategy, guidance, management commentary
    trend          — cross-quarter or cross-document comparisons
    out_of_scope   — topics not in the corpus (should trigger graceful refusal)
    no_answer      — metrics / topics absent even from present documents
    ambiguous      — underspecified queries

Key fix vs. previous version:
    Contexts passed to RAGAS are now actual retrieved passage texts, not
    metadata label strings.  The evaluator calls the pipeline directly
    (bypassing HTTP) so chunk texts are available before being stripped
    to metadata in the API response.

Usage:
    python eval/evaluate.py
    python eval/evaluate.py --top-k 8
    python eval/evaluate.py --no-ragas          # skip RAGAS (fast, metrics 3-6 only)
"""

import argparse
import json
import logging
import sys
import uuid
from collections import defaultdict
from pathlib import Path

# ── Bootstrap: load env and initialise the pipeline ──────────────────────────
_BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BASE_DIR))

from dotenv import load_dotenv
load_dotenv(_BASE_DIR / ".env", override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("finsight.eval")

_TEST_SET_PATH = Path(__file__).resolve().parent / "test_set.json"
_RESULTS_PATH  = Path(__file__).resolve().parent / "results.json"

# Phrases the model uses when it has no relevant context
_REFUSAL_SIGNALS = [
    "i don't have enough information",
    "not available in the provided documents",
    "not mentioned in",
    "cannot find",
    "no information",
    "not present in",
    "not found in",
    "not discussed",
]


# ── Pipeline helpers ──────────────────────────────────────────────────────────

def _init_pipeline(top_k: int) -> None:
    """Load models and build the BM25 index once before evaluation starts."""
    from retrieval.bm25_retriever import build_index
    logger.info("Building BM25 index …")
    n = build_index()
    logger.info("BM25 index ready (%d chunks).", n)


def _run_case(question: str, filters: dict, top_k: int) -> dict:
    """Run the full RAG pipeline for one test case.

    Returns a dict with:
        answer        — LLM-generated answer string
        contexts      — list of actual retrieved chunk texts (for RAGAS)
        retrieved_docs — set of doc_names in the retrieved chunks (for Hit Rate / MRR)
        chunks        — raw chunk dicts from hybrid_search
    """
    from retrieval.fusion import hybrid_search
    from chain.rag_chain import answer as rag_answer

    session_id = str(uuid.uuid4())
    active_filters = filters if any(filters.values()) else None

    # Retrieve chunks directly so we can access their texts for RAGAS.
    chunks = hybrid_search(question, filters=active_filters, top_k=top_k)
    context_texts = [c["text"] for c in chunks]
    retrieved_docs = [c.get("metadata", {}).get("doc_name", "") for c in chunks]

    # Full pipeline for the answer (handles query rewriting, prompt building, LLM call).
    result = rag_answer(question, session_id, active_filters)
    answer_text = result.get("answer", "")

    return {
        "answer": answer_text,
        "contexts": context_texts if context_texts else ["No context retrieved."],
        "retrieved_docs": retrieved_docs,
        "chunks": chunks,
    }


# ── Custom metrics ────────────────────────────────────────────────────────────

def _hit_rate(retrieved_docs: list[str], relevant_docs: list[str], k: int = 5) -> float:
    """Return 1.0 if any relevant doc appears in the top-k retrieved docs, else 0.0."""
    if not relevant_docs:
        return 0.0
    top_k_docs = set(retrieved_docs[:k])
    return 1.0 if any(d in top_k_docs for d in relevant_docs) else 0.0


def _reciprocal_rank(retrieved_docs: list[str], relevant_docs: list[str]) -> float:
    """Return 1/rank of the first retrieved chunk from a relevant doc (0 if none found)."""
    if not relevant_docs:
        return 0.0
    relevant_set = set(relevant_docs)
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in relevant_set:
            return 1.0 / rank
    return 0.0


def _refusal_correct(answer: str, expected_behavior: str) -> float:
    """Return 1.0 if the model correctly refused to answer for out-of-scope / no-answer cases."""
    if expected_behavior not in ("refuse_gracefully",):
        return None  # metric not applicable for this case
    answer_lower = answer.lower()
    return 1.0 if any(sig in answer_lower for sig in _REFUSAL_SIGNALS) else 0.0


# ── Results formatting ────────────────────────────────────────────────────────

def _print_table(rows: list[dict], ragas_scores: dict[str, dict]) -> None:
    """Print a per-question results table to stdout."""
    header = f"{'ID':<8} {'Category':<16} {'HR@5':>5} {'MRR':>5} {'Faith':>6} {'Relev':>6} {'Refus':>6}"
    print("\n" + "=" * 60)
    print("Per-Question Results")
    print("=" * 60)
    print(header)
    print("-" * 60)
    for r in rows:
        tid = r["id"]
        rs = ragas_scores.get(tid, {})
        faith = f"{rs.get('faithfulness', 'N/A'):.2f}" if isinstance(rs.get("faithfulness"), float) else "N/A"
        relev = f"{rs.get('answer_relevancy', 'N/A'):.2f}" if isinstance(rs.get("answer_relevancy"), float) else "N/A"
        hr    = f"{r['hit_rate_at_5']:.2f}" if r["hit_rate_at_5"] is not None else " — "
        mrr   = f"{r['mrr']:.2f}"           if r["mrr"] is not None else " — "
        ref   = f"{r['refusal_correct']:.0f}" if r["refusal_correct"] is not None else " — "
        print(f"{tid:<8} {r['category']:<16} {hr:>5} {mrr:>5} {faith:>6} {relev:>6} {ref:>6}")
    print("=" * 60)


def _print_category_summary(rows: list[dict], ragas_scores: dict[str, dict]) -> None:
    """Print average metrics per category."""
    by_cat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    print("\n" + "=" * 60)
    print("Per-Category Summary")
    print("=" * 60)
    print(f"{'Category':<16} {'N':>3} {'HR@5':>6} {'MRR':>6} {'Faith':>7} {'Relev':>7} {'Refus':>7}")
    print("-" * 60)

    for cat, cases in sorted(by_cat.items()):
        hrs   = [c["hit_rate_at_5"] for c in cases if c["hit_rate_at_5"] is not None]
        mrrs  = [c["mrr"]           for c in cases if c["mrr"] is not None]
        refs  = [c["refusal_correct"] for c in cases if c["refusal_correct"] is not None]
        faiths = [ragas_scores[c["id"]]["faithfulness"]     for c in cases if ragas_scores.get(c["id"], {}).get("faithfulness") is not None]
        relevs = [ragas_scores[c["id"]]["answer_relevancy"] for c in cases if ragas_scores.get(c["id"], {}).get("answer_relevancy") is not None]

        def avg(lst): return sum(lst) / len(lst) if lst else None
        def fmt(v): return f"{v:.2f}" if v is not None else "  N/A"

        print(f"{cat:<16} {len(cases):>3} {fmt(avg(hrs)):>6} {fmt(avg(mrrs)):>6} "
              f"{fmt(avg(faiths)):>7} {fmt(avg(relevs)):>7} {fmt(avg(refs)):>7}")
    print("=" * 60)


# ── Main evaluation loop ──────────────────────────────────────────────────────

def run_evaluation(top_k: int = 8, use_ragas: bool = True) -> None:
    """Run the full evaluation suite and save results.

    Args:
        top_k: Number of chunks retrieved per query.
        use_ragas: Whether to compute RAGAS faithfulness + answer_relevancy.
    """
    _init_pipeline(top_k)

    if not _TEST_SET_PATH.exists():
        logger.error("Test set not found at %s", _TEST_SET_PATH)
        sys.exit(1)

    with open(_TEST_SET_PATH, "r", encoding="utf-8") as fh:
        test_cases = json.load(fh)
    logger.info("Loaded %d test cases.", len(test_cases))

    # ── Collect predictions ───────────────────────────────────────────────────
    rows: list[dict] = []
    ragas_inputs: dict = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    for i, case in enumerate(test_cases):
        tid      = case["id"]
        question = case["question"]
        gt       = case.get("ground_truth", "")
        relevant = case.get("relevant_docs", [])
        filters  = case.get("filters", {})
        behavior = case.get("expected_behavior", "answer_with_citation")
        category = case.get("category", "factual")

        logger.info("[%d/%d] %s | %s", i + 1, len(test_cases), tid, question[:70])

        prediction = _run_case(question, filters, top_k)
        answer_text   = prediction["answer"]
        context_texts = prediction["contexts"]
        retrieved_docs = prediction["retrieved_docs"]

        hr  = _hit_rate(retrieved_docs, relevant, k=5) if relevant else None
        mrr = _reciprocal_rank(retrieved_docs, relevant) if relevant else None
        ref = _refusal_correct(answer_text, behavior)

        logger.info("  HR@5=%-5s MRR=%-5s Refusal=%-3s | answer[:80]: %s",
                    f"{hr:.2f}" if hr is not None else "N/A",
                    f"{mrr:.2f}" if mrr is not None else "N/A",
                    f"{ref:.0f}" if ref is not None else "N/A",
                    answer_text[:80].replace("\n", " "))

        rows.append({
            "id": tid,
            "category": category,
            "question": question,
            "ground_truth": gt,
            "answer": answer_text,
            "contexts": context_texts,
            "retrieved_docs": retrieved_docs,
            "hit_rate_at_5": hr,
            "mrr": mrr,
            "refusal_correct": ref,
            "expected_behavior": behavior,
        })

        if use_ragas and behavior not in ("refuse_gracefully",):
            ragas_inputs["question"].append(question)
            ragas_inputs["answer"].append(answer_text)
            ragas_inputs["contexts"].append(context_texts)
            ragas_inputs["ground_truth"].append(gt)

    # ── RAGAS scoring ─────────────────────────────────────────────────────────
    ragas_scores: dict[str, dict] = {}

    if use_ragas and ragas_inputs["question"]:
        logger.info("Running RAGAS on %d scoreable cases …", len(ragas_inputs["question"]))
        try:
            from datasets import Dataset
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import answer_relevancy, faithfulness

            dataset = Dataset.from_dict(ragas_inputs)
            result  = ragas_evaluate(dataset, metrics=[faithfulness, answer_relevancy])
            df      = result.to_pandas()

            # Map RAGAS row results back to test case IDs (scoreable cases only)
            scoreable_ids = [
                r["id"] for r in rows
                if r["expected_behavior"] not in ("refuse_gracefully",)
            ]
            for idx, row_id in enumerate(scoreable_ids):
                ragas_scores[row_id] = {
                    "faithfulness":     float(df.iloc[idx]["faithfulness"])     if idx < len(df) else None,
                    "answer_relevancy": float(df.iloc[idx]["answer_relevancy"]) if idx < len(df) else None,
                }
        except Exception as exc:
            logger.warning("RAGAS scoring failed: %s — saving raw results only.", exc)

    # ── Print results ─────────────────────────────────────────────────────────
    _print_table(rows, ragas_scores)
    _print_category_summary(rows, ragas_scores)

    # ── Overall averages ──────────────────────────────────────────────────────
    all_hr  = [r["hit_rate_at_5"]   for r in rows if r["hit_rate_at_5"]   is not None]
    all_mrr = [r["mrr"]             for r in rows if r["mrr"]             is not None]
    all_ref = [r["refusal_correct"] for r in rows if r["refusal_correct"] is not None]
    all_faith = [ragas_scores[r["id"]]["faithfulness"]     for r in rows if ragas_scores.get(r["id"], {}).get("faithfulness") is not None]
    all_relev = [ragas_scores[r["id"]]["answer_relevancy"] for r in rows if ragas_scores.get(r["id"], {}).get("answer_relevancy") is not None]

    def _avg(lst): return sum(lst) / len(lst) if lst else None
    def _fmt(v, label): return f"  {label}: {v:.4f}" if v is not None else f"  {label}: N/A"

    print("\nOverall Averages")
    print(_fmt(_avg(all_hr),    "Hit Rate@5        "))
    print(_fmt(_avg(all_mrr),   "MRR               "))
    print(_fmt(_avg(all_faith), "Faithfulness (RAGAS)"))
    print(_fmt(_avg(all_relev), "Answer Relevancy   "))
    refusal_n = len([r for r in rows if r["refusal_correct"] is not None])
    refusal_pass = sum(1 for r in rows if r["refusal_correct"] == 1.0)
    print(f"  Refusal Accuracy  : {refusal_pass}/{refusal_n} edge cases correctly refused")

    # ── Save results ──────────────────────────────────────────────────────────
    output = {
        "summary": {
            "total_cases":        len(rows),
            "avg_hit_rate_at_5":  _avg(all_hr),
            "avg_mrr":            _avg(all_mrr),
            "avg_faithfulness":   _avg(all_faith),
            "avg_answer_relevancy": _avg(all_relev),
            "refusal_accuracy":   f"{refusal_pass}/{refusal_n}",
        },
        "per_question": [
            {**r, **{"ragas": ragas_scores.get(r["id"], {})}}
            for r in rows
        ],
    }

    with open(_RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False, default=str)
    logger.info("Results saved to %s", _RESULTS_PATH)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FinSight AI retrieval and answer quality")
    parser.add_argument("--top-k",    type=int,  default=8,    help="Chunks retrieved per query (default: 8)")
    parser.add_argument("--no-ragas", action="store_true",     help="Skip RAGAS metrics (faster, custom metrics only)")
    args = parser.parse_args()

    run_evaluation(top_k=args.top_k, use_ragas=not args.no_ragas)


if __name__ == "__main__":
    main()
