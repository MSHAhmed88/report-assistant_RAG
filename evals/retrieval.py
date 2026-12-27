"""Scores the search: how often the passages it finds are on a page that answers the question.

Run it with: bash scripts/run_retrieval_eval.sh
"""
import argparse
import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from statistics import median

from evals.build_index import build, settings
from evals.questions import SPLITS, Question, load_questions
from evals.reports import FOLDER
from rag.index import Hit, ReportIndex

RESULTS = FOLDER / "results"
PASSAGES = 3  # given to the language model for each question
EACH_REPORT = 2  # for a comparison, so that neither report is crowded out

METHODS: dict[str, Callable[[ReportIndex, str, list[int], int], list[Hit]]] = {
    "keyword": lambda index, question, report_ids, limit: index.search_keywords(question, report_ids, limit),
    "meaning": lambda index, question, report_ids, limit: index.search_meaning(question, report_ids, limit),
}


def find(index: ReportIndex, question: Question, ids: dict[str, int], method: str,
         all_reports: bool = False) -> list[Hit]:
    """The passages the app would use. all_reports ignores which reports are ticked, to show how much ticking helps."""
    search = METHODS[method]
    comparison = question.kind == "comparison"
    if all_reports:
        return search(index, question.question, list(ids.values()), 2 * EACH_REPORT if comparison else PASSAGES)
    ticked = [ids[report] for report in question.reports]
    if comparison:
        return [hit for report_id in ticked for hit in search(index, question.question, [report_id], EACH_REPORT)]
    return search(index, question.question, ticked, PASSAGES)


def is_found(question: Question, hits: list[Hit], ids: dict[str, int]) -> bool | None:
    """Whether a page that answers the question was found: in both reports, for a comparison.

    None if the report has no answer, because then there is nothing to find.
    """
    if question.kind == "unanswerable":
        return None
    pages = {(hit.report_id, hit.page) for hit in hits}
    found = [any((ids[e.report], page) in pages for page in e.pages) for e in question.expected]
    return all(found) if question.kind == "comparison" else any(found)


def run(index: ReportIndex, questions: list[Question], ids: dict[str, int], methods: list[str], results: Path,
        all_reports: bool = False) -> Path:
    """Search for every question, print the scores and save the details."""
    names = {report_id: name for name, report_id in ids.items()}
    answers, misses = [], []
    for method in methods:
        for q in questions:
            start = time.perf_counter()
            hits = find(index, q, ids, method, all_reports)
            seconds = time.perf_counter() - start
            found = is_found(q, hits, ids)
            places = [{"report": names[h.report_id], "page": h.page, "score": round(h.score, 4)} for h in hits]
            answers.append({"id": q.id, "kind": q.kind, "split": q.split, "method": method, "found": found,
                            "seconds": round(seconds, 4), "hits": places})
            if found is False:
                expected = " and ".join(f"{e.report} {' or '.join(f'p{page}' for page in e.pages)}" for e in q.expected)
                got = ", ".join(f"{place['report']} p{place['page']}" for place in places) or "nothing"
                misses.append(f"{method}, {q.id}: expected {expected}; found {got}")

    _print_scores(answers, methods)
    print("\nMisses:" if misses else "\nNo misses.", *misses, sep="\n")
    now = datetime.now()
    results.mkdir(parents=True, exist_ok=True)
    file = results / f"retrieval-{now:%Y%m%d-%H%M%S}.json"
    saved = {"time": now.isoformat(timespec="seconds"), "settings": {**settings(), "all_reports": all_reports},
             "answers": answers}
    file.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    print(f"\nSaved to {file}")
    return file


def _print_scores(answers: list[dict], methods: list[str]) -> None:
    kinds = ("single", "comparison")
    totals = {kind: len({a["id"] for a in answers if a["kind"] == kind}) for kind in kinds}
    print(f"{'':12}" + "".join(f"{f'{kind} ({totals[kind]})':18}" for kind in kinds) + "typical seconds")
    for method in methods:
        rows = [a for a in answers if a["method"] == method]
        scores = [f"{sum(a['found'] is True for a in rows if a['kind'] == kind)}/{totals[kind]}" for kind in kinds]
        typical = median(a["seconds"] for a in rows) if rows else 0
        print(f"{method:12}" + "".join(f"{score:18}" for score in scores) + f"{typical:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the search on the agreed questions.")
    parser.add_argument("--split", choices=SPLITS, default="test", help="use practice while changing the search")
    parser.add_argument("--method", choices=METHODS, help="score one method instead of all of them")
    parser.add_argument("--all-reports", action="store_true", help="search every report, not only the ticked ones")
    args = parser.parse_args()
    index, ids = build()
    run(index, load_questions(split=args.split), ids, [args.method] if args.method else list(METHODS), RESULTS,
        args.all_reports)


if __name__ == "__main__":
    main()
