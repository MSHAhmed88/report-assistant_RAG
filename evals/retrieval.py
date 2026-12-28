"""Scores the search in two ways: how often it finds a page that answers the question, and how often the
passages it finds contain the answer itself, which is what the language model will read.

Run it with: bash scripts/run_retrieval_eval.sh
"""
import argparse
import ast
import hashlib
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from statistics import median

from evals.build_index import build, settings
from evals.langfuse_copy import copy_in_time
from evals.questions import SPLITS, Expected, Question, contains, load_questions
from evals.reports import FOLDER, fingerprint
from rag import keywords, reranker
from rag.index import METHODS, Hit, ReportIndex
from rag.ingest import ReportError

RESULTS = FOLDER / "results"
RAG = FOLDER.parent / "rag"
SEARCH_CODE = ("__init__", "embedder", "index", "ingest", "keywords", "models", "reranker", "vectors")
PASSAGES = 3  # given to the language model for each question
EACH_REPORT = 2  # for a comparison, so that neither report is crowded out


def find(index: ReportIndex, question: Question, ids: dict[str, int], method: str,
         all_reports: bool = False) -> list[Hit]:
    """The passages the app would use. all_reports ignores which reports are ticked, to show how much ticking helps."""
    comparison = question.kind == "comparison"
    if all_reports:
        return index.search(question.question, list(ids.values()), 2 * EACH_REPORT if comparison else PASSAGES, method)
    ticked = [ids[report] for report in question.reports]
    if comparison:
        return [hit for report_id in ticked for hit in index.search(question.question, [report_id], EACH_REPORT, method)]
    return index.search(question.question, ticked, PASSAGES, method)


def is_found(question: Question, hits: list[Hit], ids: dict[str, int]) -> bool | None:
    """Whether a page that answers the question was found: in both reports, for a comparison.

    None if the report has no answer, because then there is nothing to find.
    """
    if question.kind == "unanswerable":
        return None
    return _covers(question, {e.report for e in question.expected for hit in hits if _on_page(hit, e, ids)})


def is_answered(question: Question, hits: list[Hit], ids: dict[str, int]) -> bool | None:
    """Stricter than is_found: the passages must contain the agreed quote, not only come from the right page."""
    if question.kind == "unanswerable":
        return None
    return _covers(question, {e.report for e in question.expected for hit in hits
                              if _on_page(hit, e, ids) and contains(hit.text, e.quote)})


def _on_page(hit: Hit, expected: Expected, ids: dict[str, int]) -> bool:
    return hit.report_id == ids[expected.report] and hit.page in expected.pages


def _covers(question: Question, reports: set[str]) -> bool:
    return reports == set(question.reports) if question.kind == "comparison" else bool(reports)


def run(index: ReportIndex, questions: list[Question], ids: dict[str, int], methods: list[str], results: Path,
        all_reports: bool = False, split: str | None = None, index_name: str | None = None) -> Path:
    """Search for every question, print the scores and save the details."""
    names = {report_id: name for name, report_id in ids.items()}
    answers, misses = [], []
    for method in methods:
        for q in questions:
            start = time.perf_counter()
            hits = find(index, q, ids, method, all_reports)
            seconds = time.perf_counter() - start
            found = is_found(q, hits, ids)
            places = [{"report": names[h.report_id], "page": h.page, "passage": h.passage_id,
                       "score": round(h.score, 4)} for h in hits]
            answers.append({"id": q.id, "kind": q.kind, "split": q.split, "method": method, "found": found,
                            "answered": is_answered(q, hits, ids), "seconds": round(seconds, 4), "hits": places})
            if found is False:
                expected = " and ".join(f"{e.report} {' or '.join(f'p{page}' for page in e.pages)}" for e in q.expected)
                got = ", ".join(f"{place['report']} p{place['page']}" for place in places) or "nothing"
                misses.append(f"{method}, {q.id}: expected {expected}; found {got}")

    _print_scores(answers, methods)
    print("\nMisses:" if misses else "\nNo misses.", *misses, sep="\n")
    return save(results, "retrieval", {
        "settings": {**describe(index_name), "split": split, "all_reports": all_reports}, "answers": answers})


def describe(index_name: str | None) -> dict:
    """What produced a set of results, so that two versions of the search can't be confused."""
    code = "".join(meaning(RAG / f"{name}.py") for name in SEARCH_CODE if (RAG / f"{name}.py").exists())
    return {**settings(), "reranker": reranker.MODEL, "reranker_revision": reranker.REVISION,
            "passages": PASSAGES, "each_report": EACH_REPORT,
            "sqlite": keywords.sqlite3.sqlite_version, "python": platform.python_version(),
            "index": index_name, "code": hashlib.sha256(code.encode()).hexdigest()[:12],
            "questions": fingerprint(FOLDER / "retrieval.toml")[:12]}


def meaning(file: Path) -> str:
    """The code without its comments, or the default method, which are edited once the scores are known."""
    tree = ast.parse(file.read_text(encoding="utf-8"))
    tree.body = [part for part in tree.body if not (
        isinstance(part, ast.Assign) and getattr(part.targets[0], "id", None) == "DEFAULT_METHOD")]
    return f"{file.name} {ast.dump(tree)}"


def save(results: Path, name: str, details: dict) -> Path:
    """Save results as JSON under a name that includes the time."""
    now = datetime.now()
    results.mkdir(parents=True, exist_ok=True)
    file = results / f"{name}-{now:%Y%m%d-%H%M%S-%f}.json"
    file.write_text(json.dumps({"time": now.isoformat(timespec="seconds"), **details}, indent=1), encoding="utf-8")
    print(f"\nSaved to {file}")
    return file


def _print_scores(answers: list[dict], methods: list[str]) -> None:
    kinds = ("single", "comparison")
    totals = {kind: len({a["id"] for a in answers if a["kind"] == kind}) for kind in kinds}
    columns = [(result, kind) for result in ("found", "answered") for kind in kinds]
    print(f"{'':12}{'right page found':34}{'answer in the passages':34}typical")
    print(f"{'':12}" + "".join(f"{f'{kind} ({totals[kind]})':17}" for _, kind in columns) + "seconds")
    for method in methods:
        rows = [a for a in answers if a["method"] == method]
        scores = [f"{sum(a[result] is True for a in rows if a['kind'] == kind)}/{totals[kind]}"
                  for result, kind in columns]
        typical = median(a["seconds"] for a in rows) if rows else 0
        print(f"{method:12}" + "".join(f"{score:17}" for score in scores) + f"{typical:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the search on the agreed questions.")
    parser.add_argument("--split", choices=SPLITS, default="test", help="use practice while changing the search")
    parser.add_argument("--method", choices=METHODS, help="score one method instead of all of them")
    parser.add_argument("--all-reports", action="store_true", help="search every report, not only the ticked ones")
    parser.add_argument("--label", help="a name for this version of the search, shown in Langfuse")
    args = parser.parse_args()
    try:
        index, ids = build()
    except ReportError as e:  # a report or a model hasn't been downloaded yet, and the message says how
        raise SystemExit(str(e)) from e
    questions = load_questions(split=args.split)
    file = run(index, questions, ids, [args.method] if args.method else list(METHODS), RESULTS,
               args.all_reports, args.split, index.folder.name)
    if args.all_reports:
        print("Many facts are repeated every year. The same answer in another year's report is counted as wrong here,\n"
              "so these scores make searching every report look worse than it is.")
    if args.split != "practice":  # practice runs are for trying things out
        copy_in_time(file, args.label)


if __name__ == "__main__":
    main()
