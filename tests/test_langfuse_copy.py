import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from evals import langfuse_copy
from evals.langfuse_copy import DATASET, connect, copy_in_time, copy_run, copy_safely
from evals.questions import Expected, Question
from rag import traces

QUESTIONS = [
    Question("staff", "single", "test", "How many staff?", ("acme-2024",),
             (Expected("acme-2024", (4, 9), "29,600 staff"),)),
    Question("growth", "comparison", "test", "Did sales grow?", ("acme-2024", "acme-2025"),
             (Expected("acme-2024", (7,), "sales of 5"), Expected("acme-2025", (8,), "sales of 6"))),
    Question("moon", "unanswerable", "test", "Is there a moon base?", ("acme-2024",), ()),
]


class FakeLangfuse:
    """Keeps what it is given, and behaves like the real one: a question that fails is left out, and results that
    don't arrive are never reported. lost names what doesn't arrive, and late is how many looks it takes to show up.
    """

    def __init__(self, broken: Exception | None = None, lost: str | None = None, late: int = 0):
        self.items, self.saves, self.experiments, self.broken = {}, 0, [], broken
        self.lost, self.late, self.link = lost, late, "https://langfuse.test/{}"
        self.api = SimpleNamespace(experiments=SimpleNamespace(list_items=self._list_items),
                                   scores=SimpleNamespace(get_many=self._get_scores))

    def _list_items(self, *, from_start_time, experiment_id, fields, limit, cursor):
        self.late -= 1
        [experiment] = [e for e in self.experiments if e.id == experiment_id]
        items = [] if self.lost == "questions" or self.late >= 0 else [
            SimpleNamespace(experiment_item_id=r.item.id, scores=None if self.lost == "scores" else r.evaluations)
            for r in experiment.results]
        start = int(cursor or 0)  # two on each page, to check that every page is read
        more = str(start + 2) if start + 2 < len(items) else None
        return SimpleNamespace(data=items[start:start + 2], meta=SimpleNamespace(cursor=more))

    def _get_scores(self, *, experiment_id, limit, cursor):
        [experiment] = [e for e in self.experiments if e.id == experiment_id]
        scores = [] if self.lost == "totals" else [SimpleNamespace(name=n, value=v) for n, v in experiment.totals.items()]
        return SimpleNamespace(data=scores, meta=SimpleNamespace(cursor=None))

    def create_dataset(self, *, name, description):
        if self.broken:
            raise self.broken
        self.dataset = name

    def create_dataset_item(self, *, dataset_name, id, input, expected_output, metadata):
        assert dataset_name == self.dataset
        self.saves += 1
        self.items[id] = SimpleNamespace(id=id, input=input, expected_output=expected_output, metadata=metadata)

    def get_dataset(self, name):
        assert name == self.dataset
        return SimpleNamespace(items=list(self.items.values()))

    def run_experiment(self, *, name, run_name, description, data, task, evaluators, run_evaluators, max_concurrency,
                       metadata, experiment_id):
        results = []
        for item in data:
            try:
                output = task(item=item)
            except Exception:
                continue
            given = dict(input=item.input, output=output, expected_output=item.expected_output, metadata=item.metadata)
            scores = [score for evaluator in evaluators for score in evaluator(**given)]
            results.append(SimpleNamespace(item=item, output=output, evaluations=scores))
        totals = [score for evaluator in run_evaluators for score in evaluator(item_results=results)]
        self.experiments.append(SimpleNamespace(
            id=experiment_id, name=name, run_name=run_name, results=results, totals={t.name: t.value for t in totals},
            max_concurrency=max_concurrency, metadata=metadata))
        return SimpleNamespace(item_results=results, experiment_url=self.link and self.link.format(len(self.experiments)))


def answer(id, kind, method, found, answered, seconds=0.5):
    return {"id": id, "kind": kind, "split": "test", "method": method, "found": found, "answered": answered,
            "seconds": seconds, "hits": [{"report": "acme-2024", "page": 4, "passage": 17, "score": 0.9}]}


@pytest.fixture
def results(tmp_path):
    file = tmp_path / "retrieval-1.json"
    file.write_text(json.dumps({
        "time": "2026-12-27T16:11:48",
        "settings": {"model": "bge", "passage_limit": 250, "versions": {"numpy": "2"}, "split": "test",
                     "all_reports": False},
        "answers": [answer("staff", "single", "keyword", False, False), answer("growth", "comparison", "keyword", True, False),
                    answer("moon", "unanswerable", "keyword", None, None),
                    answer("staff", "single", "both", True, True, 0.7), answer("growth", "comparison", "both", True, True),
                    answer("moon", "unanswerable", "both", None, None)]}), encoding="utf-8")
    return file


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A .env file for a test, so that the real keys are never used."""
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)

    def write(public="", secret="", address="https://langfuse.test"):
        file = tmp_path / ".env"
        file.write_text(f"LANGFUSE_PUBLIC_KEY={public}\nLANGFUSE_SECRET_KEY={secret}\nLANGFUSE_BASE_URL={address}\n")
        return file
    return write


def test_no_client_without_keys(env, tmp_path):
    assert connect(env()) is None
    assert connect(tmp_path / "missing") is None


def test_one_key_without_the_other_is_a_mistake(env):
    with pytest.raises(ValueError, match="LANGFUSE_SECRET_KEY"):
        connect(env(public="pk-test"))


def test_keys_and_address_come_from_the_file(env, monkeypatch):
    monkeypatch.setattr(traces, "Langfuse", lambda **given: given)
    given = connect(env("pk-test", "sk-test"))
    assert (given["public_key"], given["secret_key"], given["base_url"]) == ("pk-test", "sk-test", "https://langfuse.test")


def test_each_question_is_saved_once_under_its_own_id(results):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    assert client.dataset == DATASET
    assert set(client.items) == {"staff", "growth", "moon"} and client.saves == 3
    assert client.items["staff"].input == {"question": "How many staff?", "reports": ["acme-2024"]}
    assert client.items["staff"].expected_output == [{"report": "acme-2024", "pages": [4, 9], "quote": "29,600 staff"}]
    assert client.items["moon"].expected_output == "The report doesn't say"


def test_only_questions_that_changed_are_saved_again(results, tmp_path):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    client.items["staff"].input = {"question": "An older wording", "reports": ["acme-2024"]}
    second = tmp_path / "retrieval-2.json"
    second.write_text(results.read_text())
    copy_run(client, second, QUESTIONS)
    assert client.saves == 4 and client.items["staff"].input["question"] == "How many staff?"


def test_one_experiment_for_each_method_one_question_at_a_time(results):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS, label="First version")
    assert [e.run_name for e in client.experiments] == [
        "First version (2026-12-27 16:11:48): keyword", "First version (2026-12-27 16:11:48): both"]
    assert all(e.max_concurrency == 1 for e in client.experiments)


def test_experiments_are_named_by_time_if_there_is_no_label(results):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    assert client.experiments[0].run_name == "2026-12-27 16:11:48: keyword"


def test_a_run_over_every_report_says_so(results):
    saved = json.loads(results.read_text())
    saved["settings"]["all_reports"] = True
    results.write_text(json.dumps(saved))
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    assert client.experiments[0].run_name == "2026-12-27 16:11:48: keyword, every report searched"


def test_the_saved_hits_and_scores_are_what_is_sent(results):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    keyword, both = ({r.item.id: r for r in e.results} for e in client.experiments)
    assert both["staff"].output == [{"report": "acme-2024", "page": 4, "passage": 17, "score": 0.9}]
    scores = lambda result: {s.name: s.value for s in result.evaluations}
    assert scores(keyword["staff"]) == {"found": 0, "answered": 0, "seconds": 0.5}
    assert scores(both["staff"]) == {"found": 1, "answered": 1, "seconds": 0.7}
    assert scores(both["moon"]) == {"seconds": 0.5}


def test_the_totals_match_the_local_table(results):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    assert client.experiments[0].totals == {
        "single: found": 0, "comparison: found": 1, "single: answered": 0, "comparison: answered": 0}
    assert client.experiments[1].totals == {
        "single: found": 1, "comparison: found": 1, "single: answered": 1, "comparison: answered": 1}


def test_settings_are_sent_as_text(results):
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    sent = client.experiments[0].metadata
    assert sent["model"] == "bge" and sent["passage_limit"] == "250" and sent["results_file"] == "retrieval-1.json"
    assert all(isinstance(value, str) for value in sent.values())


def test_questions_that_were_not_in_the_run_are_left_out(results):
    client = FakeLangfuse()
    client.items["old"] = SimpleNamespace(id="old", input="?", expected_output=None, metadata=None)
    copy_run(client, results, QUESTIONS)
    assert "old" not in {r.item.id for r in client.experiments[0].results}


def test_copying_the_same_run_again_adds_nothing_and_says_so(results, capsys):
    client = FakeLangfuse()
    links = copy_run(client, results, QUESTIONS)
    assert "already" not in capsys.readouterr().out
    assert copy_run(client, results, QUESTIONS, label="New name") == links
    assert len(client.experiments) == 2 and "keyword is already in Langfuse" in capsys.readouterr().out


def test_a_copy_that_stopped_halfway_carries_on_where_it_stopped(results):
    client = FakeLangfuse()
    real, calls = client.run_experiment, []

    def fail_second(**given):
        calls.append(given["run_name"])
        if len(calls) == 2:
            raise ConnectionError
        return real(**given)
    client.run_experiment = fail_second
    with pytest.raises(ConnectionError):
        copy_run(client, results, QUESTIONS)
    copy_run(client, results, QUESTIONS)
    assert [e.run_name[-7:] for e in client.experiments] == ["keyword", "8: both"]


def test_two_runs_with_the_same_label_stay_apart(results, tmp_path):
    second = tmp_path / "retrieval-2.json"
    second.write_text(results.read_text())
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS, label="Same")
    copy_run(client, second, QUESTIONS, label="Same")
    assert len({e.id for e in client.experiments}) == 4


@pytest.mark.parametrize("lost, message", [
    ("questions", "0 of 3 questions arrived"), ("scores", "0 of 3 questions arrived"), ("totals", "totals didn't arrive")])
def test_results_that_never_arrive_are_noticed_and_can_be_sent_again(results, lost, message):
    with pytest.raises(RuntimeError, match=message):
        copy_run(FakeLangfuse(lost=lost), results, QUESTIONS, wait=0.05, pause=0.01)
    client = FakeLangfuse()
    copy_run(client, results, QUESTIONS)
    assert len(client.experiments) == 2


@pytest.mark.parametrize("change", ["wrong score", "sent twice", "wrong total"])
def test_results_that_differ_from_the_saved_ones_are_noticed(results, change):
    client = FakeLangfuse()
    real = client.run_experiment

    def spoil(**given):
        done = real(**given)
        experiment = client.experiments[-1]
        if change == "wrong score":
            experiment.results[0].evaluations[0].value += 1
        elif change == "sent twice":
            experiment.results.append(experiment.results[0])
        else:
            experiment.totals["single: found"] += 1
        return done
    client.run_experiment = spoil
    with pytest.raises(RuntimeError, match="arrive"):
        copy_run(client, results, QUESTIONS, wait=0.05, pause=0.01)
    assert not results.with_suffix(".langfuse").exists()


def test_results_may_take_a_while_to_arrive(results):
    assert set(copy_run(FakeLangfuse(late=3), results, QUESTIONS, wait=5, pause=0.01)) == {"keyword", "both"}


def test_a_problem_while_checking_is_tried_again(results):
    client = FakeLangfuse()
    real, calls = client._list_items, []

    def busy_once(**given):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError
        return real(**given)
    client.api.experiments.list_items = busy_once
    assert len(copy_run(client, results, QUESTIONS, wait=5, pause=0.01)) == 2


def test_a_run_saved_before_both_scores_existed_is_refused_before_sending(results):
    saved = json.loads(results.read_text())
    for row in saved["answers"]:
        del row["answered"]
    results.write_text(json.dumps(saved))
    client = FakeLangfuse()
    with pytest.raises(ValueError, match="answered"):
        copy_run(client, results, QUESTIONS)
    assert not client.items and not client.experiments


def test_one_missing_result_is_noticed(results):
    client = FakeLangfuse()
    real = client.run_experiment

    def lose_one(**given):
        return real(**{**given, "data": given["data"][1:]})
    client.run_experiment = lose_one
    with pytest.raises(RuntimeError, match="2 of 3"):
        copy_run(client, results, QUESTIONS, wait=0.05, pause=0.01)


# ---------- answers ----------

def reply(id, kind, **what):
    row = {"id": id, "kind": kind, "text": "It fell [1].", "reply": "It fell [1], [9].", "refused_by": None, "unfinished": None,
           "had_answer": True, "cites_page": True, "checks": {"cited": [1], "not_given": [9], "figures_not_found": []},
           "sources": [{"number": 1, "name": "Acme 2024, page 4", "text": "Debt fell."}],
           "seconds": {"search": 1.0, "first_word": 20.5, "total": 24.0}}
    return {**row, **what}


REFUSED = {"text": "The reports don't say.", "reply": "The reports do not say.", "refused_by": "qwen", "cites_page": None,
           "checks": {"cited": [], "not_given": [], "figures_not_found": []}}


@pytest.fixture
def replies(tmp_path):
    file = tmp_path / "answers-1.json"

    def write(marks=({}, {}, {})):
        rows = [reply("staff", "single"), reply("growth", "comparison", **REFUSED), reply("moon", "unanswerable", **REFUSED)]
        for row, given in zip(rows, marks):
            row.update({"marks": given} if given else {})
        settings = {"model": "bge", "instructions": "long " * 100}
        file.write_text(json.dumps({"time": "2026-12-27T22:00:00", "settings": settings, "answers": rows}))
        return file
    return write


def test_a_second_look_is_copied_with_the_answer(replies):
    file, client = replies(), FakeLangfuse()
    saved, look = json.loads(file.read_text()), {"copied": "Debt fell.", "judged": "Debt fell.", "chance": 0.9, "problem": None}
    saved["answers"][0]["second_look"] = look
    file.write_text(json.dumps(saved))
    copy_run(client, file, QUESTIONS, label="Final")
    outputs = {r.item.id: r.output for r in client.experiments[0].results}
    assert outputs["staff"]["second_look"] == look and "second_look" not in outputs["growth"]


def test_answers_are_copied_as_one_experiment(replies):
    client = FakeLangfuse()
    assert set(copy_run(client, replies(), QUESTIONS, label="Final")) == {"answers"}
    [experiment] = client.experiments
    assert (experiment.name, experiment.run_name) == ("Answers", "Final (2026-12-27 22:00:00): answers")
    rows = {r.item.id: r for r in experiment.results}
    assert rows["staff"].output == {"answer": "It fell [1].", "qwen_wrote": "It fell [1], [9].", "passages": ["[1] Acme 2024, page 4: Debt fell."]}
    scores = lambda id: {s.name: s.value for s in rows[id].evaluations}
    assert scores("staff") == {"wrong refusal": 0, "cites an agreed page": 1, "citations not given": 1, "figures not found": 0,
                               "first word (s)": 20.5, "seconds": 24.0}
    assert scores("growth")["wrong refusal"] == 1 and scores("moon")["correct refusal"] == 1
    assert experiment.totals == {"correct refusals": 1, "wrong refusals": 1, "citations not given": 1}


def test_text_too_long_for_a_setting_is_left_out(replies):
    client = FakeLangfuse()
    copy_run(client, replies(), QUESTIONS)
    assert client.experiments[0].metadata.keys() == {"model", "method", "results_file"}


def test_marks_added_later_are_sent_as_a_second_experiment(replies):
    client = FakeLangfuse()
    copy_run(client, replies(), QUESTIONS)
    marked = replies([{"supported": "yes", "correct": "partly"}, {}, {}])
    assert set(copy_run(client, marked, QUESTIONS)) == {"answers", "marked answers"} and len(client.experiments) == 2
    [staff] = [r for r in client.experiments[1].results if r.item.id == "staff"]
    scores = {s.name: s.value for s in staff.evaluations}
    assert (scores["passage supports it"], scores["correct"]) == (1, 0)
    assert client.experiments[1].totals["passage supports it"] == 1 and client.experiments[1].totals["correct"] == 0


def test_a_reply_that_a_person_calls_an_answer_is_not_sent_as_a_refusal(replies):
    client = FakeLangfuse()
    marks = {"supported": "yes", "correct": "yes"}
    copy_run(client, replies([marks, {**marks, "refusal": "no"}, {}]), QUESTIONS)
    assert client.experiments[0].totals["wrong refusals"] == 0 and client.experiments[0].totals["correct"] == 2


def test_a_run_that_is_not_finished_is_not_sent(replies):
    file = replies()
    saved = json.loads(file.read_text())
    file.write_text(json.dumps({**saved, "settings": {"split": "test"}, "answers": saved["answers"][:2]}))
    client = FakeLangfuse()
    with pytest.raises(ValueError, match="1 question"):
        copy_run(client, file, QUESTIONS)
    assert not client.experiments


def test_changed_marks_are_not_passed_over_in_silence(replies, capsys):
    client = FakeLangfuse()
    marks = {"supported": "yes", "correct": "yes"}
    copy_run(client, replies([marks, {}, {}]), QUESTIONS)
    copy_run(client, replies([{**marks, "correct": "no"}, {}, {}]), QUESTIONS)
    assert "marks have changed since" in capsys.readouterr().out and len(client.experiments) == 1


def test_half_marked_answers_are_not_sent(replies):
    client = FakeLangfuse()
    with pytest.raises(ValueError, match="Finish marking"):
        copy_run(client, replies([{"supported": "yes"}, {}, {}]), QUESTIONS)
    assert not client.experiments


def test_an_answer_that_never_got_a_first_word_still_has_scores(replies):
    file = replies()
    saved = json.loads(file.read_text())
    saved["answers"][2]["seconds"]["first_word"] = None
    file.write_text(json.dumps(saved))
    client = FakeLangfuse()
    copy_run(client, file, QUESTIONS)
    [moon] = [r for r in client.experiments[0].results if r.item.id == "moon"]
    assert "first word (s)" not in {s.name for s in moon.evaluations}


def test_a_result_for_an_unknown_question_is_an_error(results):
    with pytest.raises(ValueError, match="growth"):
        copy_run(FakeLangfuse(), results, [q for q in QUESTIONS if q.id != "growth"])


def test_without_keys_copying_is_skipped(results, capsys):
    assert copy_safely(results, QUESTIONS, connect=lambda: None) is False
    assert "no Langfuse keys" in capsys.readouterr().out


class Refused(Exception):
    status_code = 401


@pytest.mark.parametrize("error, reason", [
    (ConnectionError("sk-lf-secret"), "ConnectionError"), (Refused("sk-lf-secret"), "refused the keys")])
def test_a_langfuse_error_does_not_fail_the_run(results, capsys, error, reason):
    assert copy_safely(results, QUESTIONS, connect=lambda: FakeLangfuse(error)) is False
    printed = capsys.readouterr().out
    assert "Saved here, but not copied to Langfuse" in printed and reason in printed
    assert "sk-lf" not in printed


def test_a_copy_that_worked_prints_the_links(results, capsys):
    assert copy_safely(results, QUESTIONS, connect=FakeLangfuse) is True
    assert "keyword: https://langfuse.test/1" in capsys.readouterr().out


def test_a_missing_link_is_explained(results, capsys):
    client = FakeLangfuse()
    client.link = None
    assert copy_safely(results, QUESTIONS, connect=lambda: client) is True
    printed = capsys.readouterr().out
    assert "None" not in printed and "open the project in Langfuse" in printed


def test_a_setting_outside_the_file_wins(env, monkeypatch):
    monkeypatch.setattr(traces, "Langfuse", lambda **given: given)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://other.test")
    given = connect(env("pk-test", "sk-test"))
    assert given["base_url"] == "https://other.test" and given["timeout"] <= 20


def test_a_stuck_copy_is_stopped(results, capsys):
    start = time.perf_counter()
    copy_in_time(results, "New search", limit=1, command=[sys.executable, "-c", "import time; time.sleep(30)"])
    assert time.perf_counter() - start < 10
    printed = capsys.readouterr().out
    assert "Saved here, but Langfuse took too long" in printed and "delete that experiment" in printed
    assert f"{sys.executable} -m evals.langfuse_copy {results} --label 'New search'" in printed  # can be pasted as it is


def test_the_copy_is_given_the_file_and_label(results, tmp_path):
    seen = tmp_path / "seen"
    code = f"import sys; open({str(seen)!r}, 'w').write('|'.join(sys.argv[1:]))"
    copy_in_time(results, "With re-ranker", command=[sys.executable, "-c", code])
    assert seen.read_text() == f"{results}|--label|With re-ranker"
    copy_in_time(results, command=[sys.executable, "-c", code])
    assert seen.read_text() == str(results)


def test_the_scores_are_printed_before_the_copy_starts():
    code = ("import sys; from pathlib import Path; from evals.langfuse_copy import copy_in_time; print('scores'); "
            "copy_in_time(Path('x'), command=[sys.executable, '-c', 'print(\"copy\")'])")
    printed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=langfuse_copy.FOLDER.parent)
    assert printed.stdout.split() == ["scores", "copy"]
