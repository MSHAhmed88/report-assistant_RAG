"""Checks ChromaDB's search against an exact one.

ChromaDB looks at only some of the passages, which keeps it fast with millions of them but can miss the best one.
This compares it with NumPy, which looks at every passage. Run it with: python -m evals.exact_check
"""
import time
from statistics import mean, median

import numpy as np

from evals.build_index import build
from evals.questions import load_questions
from evals.retrieval import PASSAGES


def exact_closest(embedding: np.ndarray, passage_ids: list[int], rows: np.ndarray, limit: int) -> list[int]:
    return [passage_ids[i] for i in np.argsort(-(rows @ embedding), kind="stable")[:limit]]


def overlap(exact: list[int], found: list[int]) -> float:
    """The share of the exact results that were found."""
    return len(set(exact) & set(found)) / len(exact) if exact else 1.0


def main() -> None:
    index, ids = build()
    questions = [q for q in load_questions(split="test") if q.kind == "single"]
    shares, correct, seconds = [], {"ChromaDB": 0, "exact": 0}, {"ChromaDB": [], "exact": []}
    for q in questions:
        report_ids = [ids[report] for report in q.reports]
        embedding = index.embedder.embed_question(q.question)
        passage_ids, rows = index.vectors.all(report_ids)  # not timed: a real exact search would keep these in memory

        start = time.perf_counter()
        found = [passage_id for passage_id, _ in index.vectors.closest(embedding, report_ids, PASSAGES)]
        seconds["ChromaDB"].append(time.perf_counter() - start)
        start = time.perf_counter()
        exact = exact_closest(embedding, passage_ids, rows, PASSAGES)
        seconds["exact"].append(time.perf_counter() - start)

        shares.append(overlap(exact, found))
        pages = {page for expected in q.expected for page in expected.pages}
        for name, chosen in (("ChromaDB", found), ("exact", exact)):
            correct[name] += any(page in pages for _, page, _, _ in index.passages.get(chosen).values())

    print(f"Average overlap of the top {PASSAGES}: {mean(shares):.1%}")
    for name in correct:
        print(f"{name:10} {correct[name]}/{len(questions)} correct pages, {median(seconds[name]) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
