"""Measure retrieval recall on a labeled question set.

Input is JSONL, one object per line:
    {"question": "...", "expected_document_id": "nvidia-2025-risk-factors", "ticker": "NVDA"}

`ticker` is optional. The script ignores RETRIEVAL_SCORE_THRESHOLD so the expected
document's score can be compared against it before changing the threshold.
"""

import argparse
import json

from app.config import get_settings
from app.providers import build_models
from app.storage import build_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval recall against a labeled JSONL set.")
    parser.add_argument("--questions", required=True, help="JSONL with question and expected_document_id")
    parser.add_argument("--top-k", type=int, help="Defaults to RETRIEVAL_TOP_K")
    args = parser.parse_args()

    settings = get_settings()
    _, embeddings = build_models(settings)
    store = build_vector_store(settings, embeddings)
    top_k = args.top_k or settings.retrieval_top_k

    with open(args.questions, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise SystemExit("No questions found")

    hits = 0
    for row in rows:
        ticker = row.get("ticker")
        filter_ = {"ticker": ticker.upper()} if ticker else None
        scored = store.similarity_search_with_score(row["question"], k=top_k, filter=filter_)
        expected = row["expected_document_id"]
        score = next(
            (1 - distance for doc, distance in scored if doc.metadata.get("document_id") == expected),
            None,
        )
        hits += score is not None
        shown = f"{score:.3f}" if score is not None else "n/a"
        print(f"{'hit ' if score is not None else 'miss'} score={shown} {row['question']}")

    print(f"recall@{top_k}: {hits}/{len(rows)} = {hits / len(rows):.2f}")
    print(f"threshold: {settings.retrieval_score_threshold}")


if __name__ == "__main__":
    main()
