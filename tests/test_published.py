"""Every score on the public pages must be the one in the published results."""
import json
from statistics import median

import pytest

from evals.questions import load_questions
from evals.reports import FOLDER

PUBLISHED = FOLDER / "published"
RESULTS_PAGE = FOLDER.parent / "docs" / "report-assistant-results.md"
README = FOLDER.parent / "README.md"
RUNS = {"First version": "search-1-first-version", "Company name left out": "search-2-name-left-out",
        "Re-ranker added": "search", "Every report searched": "search-every-report"}


def rows(page, first_cell):
    """The cells of each table row that starts with these words, without bold marks."""
    lines = [line for line in page.read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    cells = [[cell.strip(" *") for cell in line.strip("|").split("|")] for line in lines]
    return [row for row in cells if row[0] == first_cell]


def scores(file, method):
    answers = [a for a in json.loads((PUBLISHED / f"{file}.json").read_text())["answers"] if a["method"] == method]
    counts = [sum(a[result] is True for a in answers if a["kind"] == kind)
              for result in ("found", "answered") for kind in ("single", "comparison")]
    return [str(count) for count in counts] + [f"{median(a['seconds'] for a in answers):.2f}"]


@pytest.mark.parametrize("version, count", [
    ("First version", 3), ("Company name left out", 3), ("Re-ranker added", 1), ("Every report searched", 4)])
def test_scores_on_the_results_page(version, count):
    table = rows(RESULTS_PAGE, version)
    assert len(table) == count
    for _, method, *shown in table:
        assert shown == scores(RUNS[version], method), method


def test_scores_in_the_readme():
    steps = [("Keyword search", "First version", "keyword"), ("Meaning search", "First version", "meaning"),
             ("Both, with the company's name left out", "Company name left out", "both"),
             ("With a re-ranker", "Re-ranker added", "reranked")]
    for name, version, method in steps:
        [row] = rows(README, name)
        assert row[1:] == scores(RUNS[version], method)[:2], name


@pytest.mark.parametrize("file", RUNS.values())
def test_published_runs_cover_the_agreed_questions(file):
    answers = json.loads((PUBLISHED / f"{file}.json").read_text())["answers"]
    agreed = {q.id for q in load_questions(split="test")}
    assert all({a["id"] for a in answers if a["method"] == m} == agreed for m in {a["method"] for a in answers})
