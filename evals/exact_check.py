"""Checks ChromaDB's search against an exact one.

ChromaDB looks at only some of the passages, which keeps it fast with millions of them but can miss the best one.
This compares it with NumPy, which looks at every passage. Run it with: python -m evals.exact_check
"""
import time
from pathlib import Path
from statistics import mean, median

import numpy as np

from evals.build_index import build
from evals.questions import Question, load_questions
from evals.retrieval import PASSAGES, RESULTS, describe, save
from rag.index import ReportIndex


def exact_closest(embedding: np.ndarray, passage_ids: list[int], rows: np.ndarray, limit: int) -> list[int]:
    return [passage_ids[i] for i in np.argsort(-(rows @ embedding), kind="stable")[:limit]]


def overlap(exact: list[int], found: list[int]) -> float:
    """The share of the exact results that were found."""
    return len(set(exact) & set(found)) / len(exact) if exact else 1.0


def compare(index: ReportIndex, questions: list[Question], ids: dict[str, int], results: Path) -> Path:
    shares, correct, seconds = [], {"ChromaDB": 0, "exact": 0}, {"ChromaDB": [], "exact": []}
    for q in questions:
        report_ids = [ids[report] for report in q.reports]
        embedding = index.embedder.embed_question(index.topic(q.question, report_ids))
        passage_ids, rows = index.vectors.all(report_ids)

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

    figures = {name: {"found": correct[name], "milliseconds": round(median(seconds[name]) * 1000, 1)} for name in correct}
    print(f"Average overlap of the top {PASSAGES}: {mean(shares):.1%}")
    for name, figure in figures.items():
        print(f"{name:10} {figure['found']}/{len(questions)} right pages, {figure['milliseconds']} ms")
    print("The exact time doesn't include loading the embeddings, which it would need to keep in memory.")
    return save(results, "exact-check", {"settings": describe(index.folder.name), "questions": len(questions),
                                         "overlap": mean(shares), **figures})


def main() -> None:
    index, ids = build()
    compare(index, [q for q in load_questions(split="test") if q.kind == "single"], ids, RESULTS)


if __name__ == "__main__":
    main()
