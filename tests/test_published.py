"""Every score on the public pages must be the one in the published results."""
import json
from statistics import mean, median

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


def common_measures(method):
    """The final search by the usual names, each as it is written on the page."""
    right = {q.id: {(e.report, page) for e in q.expected for page in e.pages} for q in load_questions(split="test")}
    answers = [a for a in json.loads((PUBLISHED / "search.json").read_text())["answers"] if a["method"] == method]
    shown = {}
    for kind, name in (("single", "one report"), ("comparison", "comparisons")):
        lists = [(right[a["id"]], [(hit["report"], hit["page"]) for hit in a["hits"]]) for a in answers if a["kind"] == kind]
        hits = [page in pages for pages, given in lists for page in given]
        shown[f"Recall, {name}"] = percent(mean(len(pages & set(given)) / len(pages) for pages, given in lists))
        shown[f"Precision, {name}"] = f"{sum(hits)} of {len(hits)} ({percent(mean(hits))})"
        if kind == "single":
            for k in (1, 3):
                found = [not pages.isdisjoint(given[:k]) for pages, given in lists]
                shown[f"Hit rate@{k}, {name}"] = f"{sum(found)} of {len(found)} ({percent(mean(found))})"
            first = [next((1 / place for place, page in enumerate(given, 1) if page in pages), 0) for pages, given in lists]
            shown[f"MRR@3, {name}"] = f"{mean(first):.2f}"
    return shown


def percent(share):
    return f"{share * 100 + 1e-9:.0f}%"  # adding a tiny amount rounds 62.5% up, as people expect


def test_the_search_by_the_usual_names():
    for column, method in enumerate(("keyword", "reranked"), start=1):
        for name, score in common_measures(method).items():
            assert rows(RESULTS_PAGE, name)[0][column] == score, (method, name)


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


def test_the_typical_times():
    for column, file in enumerate(("answers", "answers-new-questions"), start=1):
        for step, name in (("first_word", "First word"), ("total", "Whole answer")):
            for kind, count in (("one report", 1), ("two reports", 2)):
                times = [a["seconds"][step] for a in answers_of(file) if len(a["reports"]) == count and a["seconds"][step] is not None]
                assert rows(RESULTS_PAGE, f"{name}, {kind}")[0][column] == f"{median(times):.1f}", (file, name, kind)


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


def test_correct_answers_about_one_report_and_two():
    for column, file in enumerate(ANSWER_RUNS, start=1):
        for name, kind in (("Questions about one report", "single"), ("Comparisons of two reports", "comparison")):
            asked = [a for a in answers_of(file) if a["kind"] == kind]
            correct = sum(a.get("marks", {}).get("correct") == "yes" for a in asked)
            assert rows(RESULTS_PAGE, name)[0][column] == f"{correct} of {len(asked)}", (file, name)


def text_of(page):
    """The words of a page, without line ends or bold marks."""
    return " ".join(page.read_text(encoding="utf-8").replace("**", "").split())


def test_what_the_page_says_about_the_second_look():
    text, looked = text_of(RESULTS_PAGE), []
    for file, support in (("answers", "{} of {} (78%)"), ("answers-new-questions", "{} of {} (92%)")):
        given = [a for a in answers_of(file) if was_answered(a)]
        looked.append([a for a in given if a["second_look"]])
        others = [a for a in given if not a["second_look"]]
        supported = sum(a["marks"]["supported"] == "yes" for a in others)
        assert f"{supported / len(others):.0%}" in support
        assert support.format(supported, len(others)) in text
    right = [sum(a["marks"].get("correct") == "yes" for a in answers) for answers in looked]
    assert (right, [len(answers) for answers in looked]) == ([3, 2], [3, 4])
    assert "On the 50 questions, all 3 were right." in text and "On the 25 new questions, 2 were right and 2 were wrong." in text
    looks = [a["second_look"] for file in ("answers", "answers-new-questions") for a in answers_of(file) if a["second_look"]]
    repeated = sum(look["copied"].lower().startswith(("the reports don't say", "the reports do not say")) for look in looks)
    assert f"In {repeated} of {len(looks)} second looks" in text


def test_the_search_on_the_new_questions():
    asked = answers_of("answers-new-questions")
    found = {kind: (sum(bool(a["had_page"]) for a in asked if a["kind"] == kind), sum(a["kind"] == kind for a in asked))
             for kind in ("single", "comparison")}
    assert "right page for {} of {} about one report but only {} of {} comparisons".format(
        *found["single"], *found["comparison"]) in text_of(RESULTS_PAGE)


def test_the_first_marks_of_the_first_version():
    marks = [a.get("first_marks") or a.get("marks", {}) for a in answers_of("answers-1-first-version") if was_answered(a)]
    correct, supported = (sum(m.get(name) == "yes" for m in marks) for name in ("correct", "supported"))
    assert f"the first version had {correct} correct, and {supported} of {len(marks)} supported" in text_of(RESULTS_PAGE)


def test_the_question_that_code_refused_too_soon():
    [refused] = [a for a in answers_of("answers") if a["id"] == "nv24-equipment-life"]
    pages = {page for q in load_questions(split="test") if q.id == refused["id"] for e in q.expected for page in e.pages}
    best, right = refused["found"][0]["score"], max(hit["score"] for hit in refused["found"] if hit["page"] in pages)
    assert f"scored only {right:.2f}. The best passage scored {best:.2f}" in text_of(RESULTS_PAGE)
