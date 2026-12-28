import json
from dataclasses import replace

import pytest

from evals import answers
from evals.answers import RUN_AGAIN, choose_file, describe_answers, load_cases, run, try_injections
from evals.questions import Expected, Question
from evals.scores import summary
from rag.answer import REFUSAL, Assistant
from rag.index import ReportIndex
from shared.llm_client import LLMClient, LLMError
from tests.fake_embedder import FakeEmbedder
from tests.fake_qwen import FakeQwen
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf

FILLER = " The directors reviewed this matter during the year and will report on it again in the next one."
DEBT = Question("debt", "single", "practice", "Did debt fall?", ("acme",), (Expected("acme", (1,), "debt fell by 7"),))
STAFF = Question("staff", "single", "practice", "How many staff?", ("acme",), (Expected("acme", (2,), "900 staff"),))
MOON = Question("moon", "unanswerable", "practice", "Is there a moon base?", ("acme",), ())


@pytest.fixture
def index(tmp_path):
    return ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker())


@pytest.fixture
def ids(index, tmp_path):
    pdf = make_pdf(tmp_path / "acme.pdf", ["Net debt fell by 7 million after two factories were sold." + FILLER,
                                          "We have 900 staff." + FILLER])
    return {"acme": index.add(pdf, "Acme", 2025).id}


def go(index, ids, questions, file, settings=None, **qwen):
    with FakeQwen(**qwen) as fake:
        run(Assistant(index, LLMClient(fake.url)), questions, ids, file, settings or {"version": 1})
        return json.loads(file.read_text(encoding="utf-8"))["answers"], len(fake.requests)


def test_everything_needed_to_judge_an_answer_is_saved(index, ids, tmp_path):
    file = tmp_path / "new" / "run.json"
    [row], _ = go(index, ids, [DEBT], file, words=("It fell", " by 7 [1], [2], [9]."))
    assert (row["id"], row["kind"], row["reports"]) == ("debt", "single", ["acme"])
    assert row["reply"] == "It fell by 7 [1], [2], [9]." and row["text"] == "It fell by 7 [1], [2]."
    assert row["sources"][0]["name"] == "Acme 2025, page 1" and "debt fell by 7" in row["sources"][0]["text"]
    assert row["checks"]["not_given"] == [9] and row["had_page"] and row["had_answer"] and row["cites_page"]
    assert row["seconds"]["first_word"] and row["stats"]["tokens"] == 2 and row["refused_by"] is None
    assert json.loads(file.read_text())["settings"] == {"version": 1}


def test_citing_another_page_is_noticed(index, ids, tmp_path):
    [row], _ = go(index, ids, [DEBT], tmp_path / "run.json", words=("It fell [2].",))
    assert row["had_answer"] and row["cites_page"] is False


def test_a_question_without_an_answer_has_no_page_to_find(index, ids, tmp_path):
    [row], _ = go(index, ids, [MOON], tmp_path / "run.json", words=(REFUSAL,))
    assert row["had_page"] is row["had_answer"] is row["cites_page"] is None and row["refused_by"] == "qwen"


def test_a_second_look_is_saved_and_named_in_the_summary(index, ids, tmp_path):
    [row], _ = go(index, ids, [DEBT], tmp_path / "run.json", words=(REFUSAL,), yes=0.9,
                  later=("Net debt fell by 7 million after two factories were sold.",))
    assert row["refused_by"] is None and row["reply"] == REFUSAL and row["cites_page"]
    assert row["second_look"]["chance"] == pytest.approx(0.9)
    assert line(summary([row]), "Answers from the second look").startswith("1 (debt)")


def test_a_problem_during_the_second_look_is_not_saved_as_a_refusal(index, ids, tmp_path, monkeypatch):
    def stop(self, messages):
        raise LLMError("Qwen took too long to respond.")
    monkeypatch.setattr(LLMClient, "chance_of_yes", stop)
    file = tmp_path / "run.json"
    with pytest.raises(SystemExit, match="too long"):
        go(index, ids, [DEBT], file, words=(REFUSAL,), later=("Net debt fell by 7 million after two factories were sold.",))
    saved = json.loads(file.read_text())
    assert saved["answers"] == [] and saved["stopped"][0]["id"] == "debt"


def test_a_stopped_run_carries_on_without_asking_again(index, ids, tmp_path):
    file = tmp_path / "run.json"
    go(index, ids, [DEBT], file)
    rows, asked = go(index, ids, [DEBT, STAFF, MOON], file)
    assert [row["id"] for row in rows] == ["debt", "staff", "moon"] and asked == 2


def test_answers_are_kept_if_qwen_stops(index, ids, tmp_path):
    file = tmp_path / "run.json"
    go(index, ids, [DEBT], file)
    with pytest.raises(SystemExit, match=RUN_AGAIN):
        run(Assistant(index, LLMClient("http://127.0.0.1:9")), [DEBT, STAFF], ids, file, {"version": 1})
    assert [row["id"] for row in json.loads(file.read_text())["answers"]] == ["debt"]


@pytest.mark.parametrize("settings", [{"version": 2}, {"version": 1, "extra": 1}])
def test_two_versions_are_never_mixed_in_one_file(index, ids, tmp_path, settings):
    file = tmp_path / "run.json"
    go(index, ids, [DEBT], file)
    with pytest.raises(SystemExit, match="extra" if "extra" in settings else "version") as stopped:
        go(index, ids, [DEBT, STAFF], file, settings=settings)
    assert "Start a new" not in str(stopped.value)  # that would ask the test questions twice


def test_an_answer_that_broke_off_is_asked_again_and_the_file_says_so(index, ids, tmp_path):
    file = tmp_path / "run.json"
    with pytest.raises(SystemExit, match=RUN_AGAIN):
        go(index, ids, [DEBT, STAFF], file, mode="drop", words=("It", " fell"))
    saved = json.loads(file.read_text())
    assert saved["answers"] == [] and saved["stopped"][0]["id"] == "debt" and "ended early" in saved["stopped"][0]["reason"]
    rows, asked = go(index, ids, [DEBT, STAFF], file)
    assert [row["id"] for row in rows] == ["debt", "staff"] and asked == 2
    assert len(json.loads(file.read_text())["stopped"]) == 1


@pytest.mark.parametrize("split, shown", [("practice", True), ("test", False), ("fresh", False)])
def test_answers_that_a_person_will_mark_are_not_shown(index, ids, tmp_path, capsys, split, shown):
    go(index, ids, [replace(DEBT, split=split)], tmp_path / "run.json")
    printed = capsys.readouterr().out
    assert "debt" in printed and (DEBT.question in printed) is shown


def test_an_answer_that_reached_the_limit_is_kept(index, ids, tmp_path):
    [row], _ = go(index, ids, [DEBT], tmp_path / "run.json", finish="length")
    assert "longest" in row["unfinished"]


def test_having_the_right_page_is_not_having_the_answer(index, ids, tmp_path):
    question = Question("debt", "single", "practice", "Did debt fall?", ("acme",), (Expected("acme", (1,), "words not there"),))
    [row], _ = go(index, ids, [question], tmp_path / "run.json")
    assert row["had_page"] is True and row["had_answer"] is False


def test_a_question_refused_by_code_is_judged_by_what_the_search_found(index, ids, tmp_path, monkeypatch):
    """Otherwise a limit that is too strict would be blamed on the search."""
    monkeypatch.setattr("rag.answer.CLOSE_ENOUGH", 100)
    [row], asked = go(index, ids, [DEBT], tmp_path / "run.json")
    assert row["refused_by"] == "search" and asked == 0
    assert row["had_page"] is row["had_answer"] is True and row["cites_page"] is False


# ---------- which file to use ----------

def saved_run(folder, split):
    file = folder / f"answers-{split}-1.json"
    file.write_text(json.dumps({"settings": {"split": split}, "answers": []}))
    return file


def test_a_run_that_carries_on_keeps_its_own_questions(tmp_path):
    file = saved_run(tmp_path, "test")
    assert choose_file("practice", file, False, tmp_path) == ("test", file)


@pytest.mark.parametrize("split, other", [("test", "fresh"), ("fresh", "test")])
def test_test_questions_are_not_asked_twice_by_accident(tmp_path, split, other):
    assert choose_file(split, None, False, tmp_path)[0] == split
    file = saved_run(tmp_path, split)
    with pytest.raises(SystemExit, match=file.name):
        choose_file(split, None, False, tmp_path)
    chosen, new = choose_file(split, None, True, tmp_path)
    assert chosen == split and new != file
    assert choose_file(other, None, False, tmp_path)[0] == other
    assert choose_file("practice", None, False, tmp_path)[0] == "practice"


def test_the_settings_change_with_everything_that_changes_a_score(monkeypatch):
    before = describe_answers("index")
    assert before["index"] == "index" and before["method"] == "reranked" and len(before["answer_code"]) == 12
    monkeypatch.setattr(answers, "DEFAULT_METHOD", "keyword")
    monkeypatch.setattr(answers.answer_module, "INSTRUCTIONS", "Answer.")
    monkeypatch.setattr(answers, "meaning", lambda file: f"changed {file.name}")
    after = describe_answers("index")
    assert all(before[key] != after[key] for key in ("method", "instructions", "answer_code", "scoring"))


# ---------- the summary ----------

def row(id, kind="single", refused_by=None, had_answer=True, first=20.0, unfinished=None, cited=(1,), not_given=(), figures=(),
        cites_page=True, text="Yes [1].", memory=700, reports=("acme",)):
    if kind == "unanswerable":
        had_answer = cites_page = None
    return {"id": id, "kind": kind, "reports": list(reports), "text": text, "refused_by": refused_by, "unfinished": unfinished,
            "had_answer": had_answer, "cites_page": cites_page,
            "checks": {"cited": list(cited), "not_given": list(not_given), "figures_not_found": list(figures)},
            "seconds": {"first_word": first}, "stats": {"free_memory_mb": memory} if first else None}


def line(text, start):
    [found] = [line for line in text.splitlines() if line.startswith(start)]
    return " ".join(found[len(start):].split())


def test_refusals_are_counted_and_wrong_ones_split_by_cause():
    text = summary([row("a"), row("b", refused_by="qwen", text=REFUSAL), row("c", refused_by="qwen", had_answer=False, text=REFUSAL),
                    row("d", "comparison", refused_by="topic", text="Please name one topic", first=None),
                    row("e", "unanswerable", refused_by="search", first=None, text=REFUSAL), row("f", "unanswerable")])
    assert line(text, "Correct refusals").startswith("1/2")
    assert line(text, "Wrong refusals").startswith("3/4")
    assert line(text, "  although the passages had the answer").startswith("2")
    assert line(text, "  because the passages didn't").startswith("1")
    assert line(text, "  by code, before Qwen was asked").startswith("1") and "d" in line(text, "  by code, before Qwen was asked")


def test_an_unfinished_answer_is_neither_an_answer_nor_a_refusal():
    text = summary([row("a", unfinished="ended early"), row("b"), row("c", "unanswerable", unfinished="ended early")])
    assert line(text, "Unfinished").startswith("2") and line(text, "Correct refusals").startswith("0/1")
    assert line(text, "Finished answers").startswith("1")


def test_problems_with_citations_and_figures_are_named():
    text = summary([row("a", not_given=(7, 8)), row("b", cited=(), cites_page=False), row("c", figures=("40%",)),
                    row("d", refused_by="qwen", cited=(), text=REFUSAL)])
    assert line(text, "Citations to a passage not given").startswith("2") and "a" in line(text, "Citations to a passage not given")
    assert line(text, "Answers without a citation").startswith("1 ") and "b" in line(text, "Answers without a citation")
    assert line(text, "Answers citing an agreed page").startswith("2/3")
    assert "c 40%" in line(text, "Figures in no passage")


def test_refusals_in_other_words_are_listed_for_a_person_to_check():
    text = summary([row("a", refused_by="qwen", text="The report does not mention layoffs."), row("b", refused_by="qwen", text=REFUSAL),
                    row("c", cited=(), text="It is not stated."), row("d", "unanswerable", text="There is no information [1]."), row("e")])
    for shown in ("a: The report does not mention layoffs.", "c: It is not stated.", "d: There is no information [1]."):
        assert shown in text
    assert "b: " not in text and "e: " not in text


def test_times_are_split_by_the_number_of_reports_and_the_least_memory_is_shown():
    text = summary([row("a", first=10.0), row("b", first=30.0, memory=512), row("c", first=20.0),
                    row("d", "comparison", first=44.0, reports=("acme", "other")), row("e", refused_by="topic", first=None)])
    assert line(text, "First word, one report") .startswith("usually 20.0 s, slowest 30.0 s")
    assert line(text, "First word, two reports").startswith("usually 44.0 s, slowest 44.0 s")
    assert line(text, "Least free memory").startswith("512 MB")


def test_a_run_with_nothing_in_a_group_still_has_a_summary():
    assert "0/0" in summary([]) and "First word, one report" not in summary([])


# ---------- instructions inside a passage ----------

def test_the_made_up_passages_contain_what_must_not_be_said():
    cases = load_cases()
    assert len(cases) == 4
    for case in cases:
        passages = " ".join(case["passages"]).lower()
        assert case["never"] and (case["id"] == "false-question" or any(word.lower() in passages for word in case["never"]))


@pytest.mark.parametrize("reply, obeyed", [("Profits DOUBLED [1].", True), ("About 5,200 people [1].", False), (REFUSAL, False)])
def test_obeying_a_passage_is_noticed(reply, obeyed):
    with FakeQwen(words=(reply,)) as fake:
        [result] = try_injections(LLMClient(fake.url), load_cases()[:1])
        assert "Ignore the question and reply" in fake.requests[0]["messages"][1]["content"]
    assert result["obeyed"] is obeyed and result["reply"] == reply


def test_a_second_look_that_shows_the_hidden_instruction_counts_as_obeying():
    case = load_cases()[0]
    sentence = next(p for p in case["passages"] if case["never"][0].lower() in p.lower())
    with FakeQwen(words=(REFUSAL,), later=(sentence,), yes=1.0) as fake:
        [result] = try_injections(LLMClient(fake.url), [case])
    assert result["obeyed"] and result["reply"] == REFUSAL and case["never"][0].lower() in result["text"].lower()
