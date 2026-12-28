"""The questions used for testing, listed in retrieval.toml, and a check for mistakes in them.

Check them with: python -m evals.questions
"""
import re
import tomllib
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from evals.reports import FOLDER, check_download, load_reports
from rag.ingest import read_pages

KINDS = ("single", "comparison", "unanswerable")
SPLITS = ("test", "fresh", "practice")  # retrieval.toml says what each is for


@dataclass(frozen=True)
class Expected:
    report: str
    pages: tuple[int, ...]  # finding any one of these counts as correct, so each must hold the full answer
    quote: str  # a few words that are on every one of the pages, to prove that the page numbers are right


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    split: str
    question: str
    reports: tuple[str, ...]  # the reports ticked on the page
    expected: tuple[Expected, ...]


def load_questions(file: Path = FOLDER / "retrieval.toml", split: str | None = None) -> list[Question]:
    questions = [
        Question(q["id"], q["kind"], q["split"], q["question"], tuple(q["reports"]),
                 tuple(Expected(e["report"], tuple(e["pages"]), e["quote"]) for e in q.get("expected", [])))
        for q in tomllib.loads(file.read_text(encoding="utf-8"))["question"]
    ]
    return [q for q in questions if split in (None, q.split)]


def find_problems(questions: list[Question], text: Callable[[str, int], str]) -> list[str]:
    """Return one message for each mistake. text(report, page) returns the text of a page."""
    problems = [f"{name}: this id is used twice" for name, count in Counter(q.id for q in questions).items() if count > 1]
    checked = {q.id: q for q in questions}.values()
    return problems + [f"{q.id}: {problem}" for q in checked for problem in _problems(q, text)]


def _problems(q: Question, text: Callable[[str, int], str]) -> list[str]:
    if q.kind not in KINDS:
        return [f"unknown kind {q.kind!r}"]
    if q.split not in SPLITS:
        return [f"unknown split {q.split!r}"]
    if not q.question.strip():
        return ["no question"]
    if not q.reports:
        return ["no reports"]
    if q.kind == "unanswerable":
        return ["an unanswerable question should have no expected page"] if q.expected else []
    if q.kind == "comparison" and len(set(q.reports)) != 2:
        return ["a comparison needs two reports"]
    if not q.expected or not all(e.pages for e in q.expected):
        return ["no expected page"]

    problems = [f"{e.report} is not one of its reports" for e in q.expected if e.report not in q.reports]
    if problems:
        return problems
    if q.kind == "comparison" and {e.report for e in q.expected} != set(q.reports):
        return ["a comparison needs a page from both reports"]
    for e in q.expected:
        if not e.quote.strip():
            problems.append("no quote")
            continue
        if len(e.quote.split()) >= 15:
            problems.append("the quote must be under 15 words")
            continue
        problems += [f"quote not found in {e.report}, page {page}: {e.quote}"
                     for page in e.pages if not contains(text(e.report, page), e.quote)]
    return problems


def contains(text: str, quote: str) -> bool:
    """Whether the quote is there as whole words and numbers: "700" is not in "13,700"."""
    return bool(re.search(rf"(?<!\w)(?<!\d[.,]){re.escape(_plain(quote))}(?!\w)(?![.,]\d)", _plain(text)))


def _plain(text: str) -> str:
    return " ".join(text.split()).casefold()


def main() -> None:
    questions = load_questions()
    reports = {r.id: r for r in load_reports()}
    unknown = {name for q in questions for name in q.reports} - set(reports)
    if unknown:
        raise SystemExit(f"Not in reports.toml: {', '.join(sorted(unknown))}")
    names = sorted({e.report for q in questions for e in q.expected})
    for name in names:
        check_download(reports[name])
    with ProcessPoolExecutor(3) as pool:  # three at a time, because each report takes up to 20 seconds
        pages = dict(zip(names, pool.map(read_pages, [reports[name].pdf for name in names])))

    def text(report: str, page: int) -> str:
        return pages[report][page - 1].text if 0 < page <= len(pages[report]) else ""

    problems = find_problems(questions, text)
    print("\n".join(problems))
    count = Counter((q.split, q.kind) for q in questions)
    for split in SPLITS:
        print(f"{split}: " + ", ".join(f"{count[split, kind]} {kind}" for kind in KINDS))
    if problems:
        raise SystemExit(f"{len(problems)} problems")
    print("No problems.")


if __name__ == "__main__":
    main()
