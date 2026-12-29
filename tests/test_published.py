"""Every score on the public pages must be the one in the published results."""
import json
from statistics import median

import pytest

from evals.questions import load_questions
from evals.reports import FOLDER
from evals.scores import is_marked, was_answered, was_refused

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


# ---------- the answers ----------

ANSWER_RUNS = {"answers-1-first-version": "test", "answers": "test", "answers-new-questions": "fresh"}


def answers_of(file):
    return json.loads((PUBLISHED / f"{file}.json").read_text(encoding="utf-8"))["answers"]


def answer_scores(file):
    """Each measure as it is written on the pages, such as "21 of 40 (53%)"."""
    answers = answers_of(file)
    given = [a for a in answers if was_answered(a)]
    has_answer, hopeless = ([a for a in answers if (a["kind"] == "unanswerable") is none] for none in (False, True))

    def yes(rows, name):
        return sum(a["marks"].get(name) == "yes" for a in rows)

    return {"Correct answers": (yes([a for a in given if a in has_answer], "correct"), len(has_answer)),
            "Refused, though the reports have the answer": (sum(map(was_refused, has_answer)), len(has_answer)),
            "Refused, when the reports don't have the answer": (sum(map(was_refused, hopeless)), len(hopeless)),
            "The cited passage supports the answer": (yes(given, "supported"), len(given))}


@pytest.mark.parametrize("page, files", [
    (RESULTS_PAGE, ["answers-1-first-version", "answers", "answers-new-questions"]),
    (README, ["answers", "answers-new-questions"])])
def test_scores_of_the_answers(page, files):
    for column, file in enumerate(files, start=2):
        for measure, (count, total) in answer_scores(file).items():
            [row] = rows(page, measure)
            shown = f"{count} of {total}"
            # Adding a tiny amount rounds 52.5% up, as people expect
            assert row[column] in (shown, f"{shown} ({count / total * 100 + 1e-9:.0f}%)"), (file, measure)


def test_the_slowest_first_words():
    for column, file in enumerate(ANSWER_RUNS, start=2):
        for name, count in (("one report", 1), ("two reports", 2)):
            [row] = rows(RESULTS_PAGE, f"Slowest first word, {name}")
            slowest = max(a["seconds"]["first_word"] or 0 for a in answers_of(file) if len(a["reports"]) == count)
            assert row[column] == f"{slowest:.1f}", (file, name)


def test_the_causes_of_the_misses_add_up():
    for column, file in ((1, "answers"), (2, "answers-new-questions")):
        misses = [a for a in answers_of(file) if a["kind"] != "unanswerable" and a.get("marks", {}).get("correct") != "yes"]
        refused = [a for a in misses if was_refused(a)]
        found = [a for a in refused if a["had_answer"]]
        wrong = [a for a in misses if a not in refused]
        causes = {"The search didn't find the passage": len(refused) - len(found),
                  "Qwen refused, although a passage had the answer": sum(a["refused_by"] != "search" for a in found),
                  "Code refused before asking Qwen, because no passage seemed related": sum(a["refused_by"] == "search" for a in found),
                  "The answer was only partly right": sum(a["marks"]["correct"] == "partly" for a in wrong),
                  "The second look quoted the wrong sentence": sum(a["marks"]["correct"] == "no" for a in wrong)}
        for cause, count in causes.items():
            assert rows(RESULTS_PAGE, cause)[0][column] == str(count), (file, cause)
        assert rows(RESULTS_PAGE, "Total")[0][column].startswith(f"{sum(causes.values())} of ")


def test_the_typical_seconds_of_a_search():
    for name, count in (("Search of one report", 1), ("Comparison of two reports", 2)):
        [row] = rows(RESULTS_PAGE, f"{name}, typical, while asking the 50 questions")
        assert row[1] == f"{median(a['seconds']['search'] for a in answers_of('answers') if len(a['reports']) == count):.2f} seconds"


@pytest.mark.parametrize("file, split", ANSWER_RUNS.items())
def test_published_answers_are_complete_marked_and_short(file, split):
    answers = answers_of(file)
    assert sorted(a["id"] for a in answers) == sorted(q.id for q in load_questions(split=split))
    assert all(is_marked(a) for a in answers)
    assert all(len(source["text"].removesuffix(" …").split()) <= 15 for a in answers for source in a["sources"])


def test_the_marks_that_were_changed_are_shown_with_the_first_ones():
    changed = [a for a in answers_of("answers-1-first-version") if "first_marks" in a]
    assert [(a["first_marks"]["correct"], a["marks"]["correct"]) for a in changed] == [("yes", "partly")] * 3
