from collections import Counter
from dataclasses import replace

import pytest

from evals.questions import Expected, Question, find_problems, load_questions
from evals.reports import load_reports

GOOD = Question("debt", "single", "test", "Did borrowing go down?", ("acme-2025",),
                (Expected("acme-2025", (2,), "net debt fell"),))
TWO = replace(GOOD, kind="comparison", reports=("acme-2025", "acme-2024"),
              expected=(Expected("acme-2025", (2,), "net debt fell"), Expected("acme-2024", (3,), "net debt fell")))


def page_text(report, page):
    return "Net debt  fell\nsharply."


@pytest.mark.parametrize("change, message", [
    ({"expected": ()}, "no expected page"),
    ({"kind": "comparison"}, "two reports"),
    ({"kind": "unanswerable"}, "should have no expected page"),
    ({"kind": "other"}, "unknown kind"),
    ({"split": "other"}, "unknown split"),
    ({"expected": (Expected("acme-2025", (2,), "not on that page"),)}, "quote not found"),
    ({"expected": (Expected("acme-2025", (), "net debt fell"),)}, "no expected page"),
    ({"expected": (Expected("other-2025", (1,), "net debt fell"),)}, "not one of its reports"),
    ({"expected": (Expected("acme-2025", (2,), " "),)}, "no quote"),
    ({"question": " "}, "no question"),
    ({"reports": ()}, "no reports"),
    ({"reports": (), "kind": "unanswerable", "expected": ()}, "no reports"),
])
def test_each_mistake_is_named(change, message):
    problems = find_problems([replace(GOOD, **change)], page_text)
    assert len(problems) == 1 and message in problems[0] and "debt" in problems[0]


def test_good_questions_have_no_problems():
    # The quote matches although spacing and capitals differ.
    assert find_problems([GOOD, replace(TWO, id="two"), replace(GOOD, id="none", kind="unanswerable", expected=())],
                         page_text) == []


def test_comparison_needs_a_page_from_both_reports():
    problems = find_problems([replace(TWO, expected=TWO.expected[:1])], page_text)
    assert len(problems) == 1 and "both reports" in problems[0]


def test_long_quotes_are_refused():
    problems = find_problems([replace(GOOD, expected=(Expected("acme-2025", (2,), "word " * 15),))], lambda r, p: "word " * 20)
    assert len(problems) == 1 and "15 words" in problems[0]


@pytest.mark.parametrize("quote, found", [
    ("3,700 employees", False), ("700 employees", False), ("13", False), ("mploye", False),
    ("13,700 employees", True), ("employees", True), ("2.7%", True), ("7%", False),
])
def test_quotes_match_whole_words_and_numbers(quote, found):
    question = replace(GOOD, expected=(Expected("acme-2025", (2,), quote),))
    assert (find_problems([question], lambda r, p: "We have 13,700 employees; 2.7% left.") == []) == found


def test_same_id_twice_is_named():
    problems = find_problems([GOOD, GOOD], page_text)
    assert len(problems) == 1 and "twice" in problems[0]


def test_the_quote_must_be_on_every_listed_page():
    # Otherwise a wrong page would count as a correct answer.
    expected = (Expected("acme-2025", (2, 3), "net debt fell"),)
    problems = find_problems([replace(GOOD, expected=expected)], lambda r, page: "Net debt fell" if page == 2 else "Other")
    assert len(problems) == 1 and "page 3" in problems[0]


def test_the_real_questions_are_complete():
    count = Counter((q.split, q.kind) for q in load_questions())
    assert count == {("test", "single"): 30, ("test", "comparison"): 10, ("test", "unanswerable"): 10,
                     ("fresh", "single"): 14, ("fresh", "comparison"): 6, ("fresh", "unanswerable"): 5,
                     ("practice", "single"): 34, ("practice", "comparison"): 9, ("practice", "unanswerable"): 15}
    known = {r.id for r in load_reports()}
    assert all(set(q.reports) <= known for q in load_questions())


def test_questions_can_be_chosen_by_split():
    assert {q.split for q in load_questions(split="practice")} == {"practice"}
