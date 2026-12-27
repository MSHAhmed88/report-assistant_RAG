import json

import pytest

from evals.mark import main, mark
from evals.questions import Expected, Question
from evals.scores import summary
from rag.answer import REFUSAL
from tests.test_answers import line, row

QUESTIONS = [Question(id, "single", "test", f"What about {id}?", ("acme",), (Expected("acme", (4, 9), f"quote about {id}"),))
             for id in ("a", "b", "c", "d")] + [Question("moon", "unanswerable", "test", "A moon base?", ("acme",), ())]


def answered(id, **what):
    return {**row(id, **what), "question": f"What about {id}?", "sources": [
        {"number": 1, "name": "Acme 2025, page 4", "text": f"First passage for {id}"},
        {"number": 2, "name": "Acme 2025, page 7", "text": f"Second passage for {id}"}]}


@pytest.fixture
def file(tmp_path):
    def write(*rows):
        file = tmp_path / "answers.json"
        file.write_text(json.dumps({"time": "2026-12-27T20:00:00", "settings": {}, "answers": list(rows)}))
        return file
    return write


class Person:
    """Gives the prepared answers in turn, and keeps everything that was shown."""

    def __init__(self, *keys):
        self.keys, self.shown, self.asked = list(keys), "", []

    def ask(self, prompt):
        self.asked.append(prompt)
        return self.keys.pop(0)

    def show(self, text=""):
        self.shown += f"{text}\n"


def go(file, *keys):
    person = Person(*keys)
    mark(file, QUESTIONS, person.ask, person.show)
    assert person.keys == []
    return person, {r["id"]: r.get("marks") for r in json.loads(file.read_text(encoding="utf-8"))["answers"]}


def first_is_a(results):
    person = Person("q")
    mark(results, QUESTIONS, person.ask, person.show)
    return "What about a?" in person.shown


def test_each_answer_gets_two_marks(file):
    person, marks = go(file(answered("a", text="Debt fell [1].")), "y", "p")
    assert marks == {"a": {"supported": "yes", "correct": "partly"}}
    for shown in ("What about a?", "Debt fell [1].", "Acme 2025, page 4", "First passage for a", "page 4 or 9", "quote about a"):
        assert shown in person.shown
    assert "Second passage for a" not in person.shown  # it wasn't cited


def test_the_agreed_answer_is_shown_only_for_the_second_mark(file):
    person = Person("y", "q")
    seen = []
    mark(file(answered("a")), QUESTIONS, lambda prompt: (seen.append("quote about a" in person.shown), person.ask(prompt))[1], person.show)
    assert seen == [False, True]


def test_what_code_can_judge_is_not_asked(file):
    _, marks = go(file(answered("a", refused_by="qwen", text=REFUSAL), answered("b", refused_by="search", text=REFUSAL),
                       answered("c", unfinished="ended early")))
    assert marks == {"a": None, "b": None, "c": None}


def test_an_answer_without_a_citation_is_not_supported(file):
    person, marks = go(file(answered("a", cited=())), "n", "y")
    assert marks == {"a": {"refusal": "no", "supported": "no", "correct": "yes"}} and "cites nothing" in person.shown


def test_a_run_that_is_not_finished_cannot_be_marked(file):
    """The run would write over the marks, or the marks over the answers that came later."""
    results = file(answered("a"))
    saved = json.loads(results.read_text())
    results.write_text(json.dumps({**saved, "settings": {"split": "test"}}))
    with pytest.raises(SystemExit, match="4 questions"):
        go(results)


def test_scores_stay_hidden_until_every_mark_is_given(file, monkeypatch, capsys):
    results = file(answered("a"), answered("b", figures=("40%",)))
    keys = iter(["y", "q", "y", "y", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(keys))
    monkeypatch.setattr("evals.mark.load_questions", lambda: QUESTIONS)
    monkeypatch.setattr("sys.argv", ["mark", str(results)])
    main()
    printed = capsys.readouterr().out
    assert "0 of 2 answers are fully marked" in printed and "agreed page" not in printed and "40%" not in printed
    main()
    assert "Correct answers" in capsys.readouterr().out


def test_the_link_to_the_page_is_shown_with_the_agreed_answer(file):
    person = Person("y", "y")
    mark(file(answered("a")), QUESTIONS, person.ask, person.show, {"acme": "https://acme.test/report.pdf"})
    assert "https://acme.test/report.pdf#page=4" in person.shown


def test_an_answer_to_a_hopeless_question_is_only_asked_about_its_support(file):
    _, marks = go(file(answered("moon", kind="unanswerable")), "n", "n")
    assert marks == {"moon": {"refusal": "no", "supported": "no"}}


def test_a_refusal_in_other_words_is_checked(file):
    person, marks = go(file(answered("a", refused_by="qwen", text="The report does not mention layoffs.")), "y")
    assert marks == {"a": {"refusal": "yes"}} and "does not mention layoffs" in person.shown


def test_a_reply_that_is_no_refusal_is_marked_like_any_answer(file):
    results = file(answered("a", refused_by="qwen", text="The report does not mention layoffs [1]."), answered("b"))
    person, marks = go(results, *(["n", "y", "y", "y", "y"] if first_is_a(results) else ["y", "y", "n", "y", "y"]))
    assert marks == {"a": {"refusal": "no", "supported": "yes", "correct": "yes"}, "b": {"supported": "yes", "correct": "yes"}}
    assert "First passage for a" in person.shown
    assert line(summary(json.loads(results.read_text())["answers"]), "Correct answers").startswith("2/2")


def test_an_answer_that_also_says_the_reports_do_not_say_is_checked(file):
    text = "It used 76% renewable energy, but not how much in total. The reports don't say."
    person, marks = go(file(answered("moon", kind="unanswerable", text=text)), "y")
    assert marks == {"moon": {"refusal": "yes"}}
    rows = [row("moon", "unanswerable", text=text)]
    assert "moon: It used 76%" in summary(rows) and line(summary(rows), "Correct refusals").startswith("0/1")
    rows[0]["marks"] = {"refusal": "yes"}
    assert line(summary(rows), "Correct refusals").startswith("1/1")


def test_partly_is_not_an_answer_to_whether_it_is_a_refusal(file):
    person, marks = go(file(answered("a", refused_by="qwen", text="The report does not mention layoffs.")), "p", "y")
    assert marks == {"a": {"refusal": "yes"}} and len(person.asked) == 2


def test_marking_can_stop_and_carry_on(file):
    results = file(answered("a"), answered("b"))
    _, marks = go(results, "y", "y", "n", "q")
    assert sorted(len(m or {}) for m in marks.values()) == [1, 2]
    _, marks = go(results, "y")  # only what is left
    assert all(len(m) == 2 for m in marks.values())
    assert go(results)[0].asked == []


def test_the_order_is_mixed_but_always_the_same(file):
    results = file(*[answered(id) for id in "abcd"])

    def order():
        person = Person("q")
        orders = []
        for _ in range(4):
            mark(results, QUESTIONS, lambda prompt: "y", lambda text="": orders.append(text))
        return [next(id for id in "abcd" if f"What about {id}?" in text) for text in orders if "What about" in text]
    first = order()
    assert sorted(first) == list("abcd") and first != list("abcd")
    results.write_text(json.dumps({"time": "2026-12-27T20:00:00", "settings": {}, "answers": [answered(id) for id in "abcd"]}))
    assert order() == first


def test_going_back_corrects_a_mistake(file):
    _, marks = go(file(answered("a"), answered("b")), "y", "y", "b", "n", "y", "y")
    assert sorted(m["correct"] for m in marks.values()) == ["no", "yes"]


def test_going_back_from_the_start_and_unknown_keys_ask_again(file):
    person, marks = go(file(answered("a")), "b", "x", "", "Y ", "n")
    assert marks == {"a": {"supported": "yes", "correct": "no"}} and len(person.asked) == 5


def test_only_yes_counts_towards_the_targets():
    rows = [row("a"), row("b"), row("c"), row("d", refused_by="qwen", text=REFUSAL)]
    rows[0]["marks"] = {"supported": "yes", "correct": "yes"}
    rows[1]["marks"] = {"supported": "yes", "correct": "partly"}
    assert line(summary(rows), "Marked by a person").startswith("2/3")
    rows[2]["marks"] = {"supported": "no", "correct": "no"}
    text = summary(rows)
    assert line(text, "Cited passage supports the answer").startswith("2/3 (66.7%)")
    assert line(text, "Correct answers").startswith("1/4")


def test_a_reply_that_a_person_says_is_an_answer_is_not_a_refusal():
    rows = [row("a", refused_by="qwen", text="The report does not mention layoffs."), row("b", "unanswerable", refused_by="qwen", text="No moon.")]
    rows[0]["marks"], rows[1]["marks"] = {"refusal": "no"}, {"refusal": "yes"}
    text = summary(rows)
    assert line(text, "Wrong refusals").startswith("0/1") and line(text, "Correct refusals").startswith("1/1")
