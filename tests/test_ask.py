import pytest

from evals import build_index
from evals.reports import load_reports
from rag import ask, traces
from rag.keywords import Hit, Report
from tests.fake_qwen import FakeQwen

NVIDIA, MICROSOFT = Report(1, "Nvidia", 2026, 100, 300), Report(2, "Microsoft", 2026, 100, 300)
IDS = {"nvidia-2026": 1, "microsoft-2026": 2}


class FakeIndex:
    """Finds the same passages for every question. score is what the re-ranker would give the best one."""

    def __init__(self, folder, score=5.0):
        self.folder, self.score, self.more = folder / "index-abc-1", score, ""

    def reports(self):
        return [NVIDIA, MICROSOFT]

    def search(self, question, report_ids, limit):
        return [Hit(id * 10 + n, id, 20 + n, None, f"Passage {n} of report {id} is about factories." + self.more, self.score - n)
                for id in report_ids for n in range(3)]


class FakeLangfuse:
    flushed = False

    def flush(self):
        self.flushed = True


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Everything but the real models: change .index or .langfuse before asking."""
    class App:
        index, langfuse = FakeIndex(tmp_path), None
        folder = tmp_path / "traces"

        def run(self, *words, **qwen):
            with FakeQwen(**qwen) as self.qwen:
                monkeypatch.setattr(ask, "QWEN", self.qwen.url)
                ask.main(list(words))

    app = App()
    monkeypatch.setattr(build_index, "build", lambda: (app.index, IDS))
    monkeypatch.setattr(traces, "connect", lambda: app.langfuse)
    monkeypatch.setattr(ask, "TRACES", app.folder)
    return app


def test_the_passages_come_first_then_the_answer_then_the_pages_it_cites(app, capsys):
    app.run("Where are the factories?", "nvidia-2026", words=("They are", " in Taiwan. [2]"))
    shown = capsys.readouterr().out
    order = ["[1] Nvidia 2026, page 20", "Passage 0 of report 1", "They are in Taiwan. [2]", "Evidence", "[2] Nvidia 2026, page 21"]
    places = [shown.index(part) for part in order[:4]] + [shown.rindex(order[4])]
    assert places == sorted(places)
    assert "[1] Nvidia" not in shown[shown.index("Evidence"):]


def test_the_evidence_links_to_the_page_of_the_report(app, capsys):
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1]",))
    url = next(report.url for report in load_reports() if report.id == "nvidia-2026")
    assert f"{url}#page=20" in capsys.readouterr().out


def test_two_reports_can_be_compared(app, capsys):
    app.run("Which has more factories?", "nvidia-2026", "microsoft-2026", words=("Nvidia. [1][3]",))
    shown = capsys.readouterr().out
    assert "[3] Microsoft 2026, page 20" in shown[shown.index("Evidence"):]


def test_a_refusal_is_shown_once_and_without_evidence(app, capsys):
    app.run("Where are the factories?", "nvidia-2026", words=("The reports", " don't say."))
    shown = capsys.readouterr().out
    assert shown.count("The reports don't say.") == 1
    assert "Evidence" not in shown


def test_a_question_refused_before_qwen_is_answered_too(app, capsys):
    app.index.score = -11
    app.run("Who won the world cup?", "nvidia-2026")
    assert "The reports don't say." in capsys.readouterr().out
    assert app.qwen.requests == []


def test_an_answer_that_the_checks_changed_is_shown_again(app, capsys):
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1][9]",))
    shown = capsys.readouterr().out
    assert "wrong citations removed:\n\nIn Taiwan. [1]\n" in shown


def test_figures_that_are_in_no_passage_are_pointed_out(app, capsys):
    app.run("How many factories?", "nvidia-2026", words=("There are 47. [1]",))
    assert "47" in capsys.readouterr().out.split("not in the passages in this form")[1]


def test_an_answer_from_the_second_look_is_shown_with_its_page(app, capsys):
    app.run("What is passage 1 about?", "nvidia-2026", words=("The reports don't say.",), later=("Passage 1 of report 1 is about factories.",), yes=0.9)
    shown = capsys.readouterr().out
    assert 'The Nvidia 2026 report says: "Passage 1 of report 1 is about factories." [2]' in shown
    assert "[2] Nvidia 2026, page 21" in shown[shown.index("Evidence"):]


def test_the_answer_is_shown_while_it_is_written(app, monkeypatch):
    printed = []
    monkeypatch.setattr("builtins.print", lambda *words, **_: printed.append(" ".join(map(str, words))))
    app.run("Where are the factories?", "nvidia-2026", words=("They are", " in", " Taiwan.", " [1]"))
    assert " Taiwan." in printed


def test_a_passage_that_qwen_had_no_room_for_is_named(app, capsys):
    app.index.more = " and more" * 300
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1]",))
    assert "There was no room for [3], so Qwen did not read it." in capsys.readouterr().out


def test_an_answer_that_stopped_early_says_why(app, capsys):
    app.run("Where are the factories?", "nvidia-2026", words=("In Tai",), finish="length")
    assert "the end is missing" in capsys.readouterr().out


@pytest.mark.parametrize("words, problem", [
    (["Where?", "nvidia-1999"], "nvidia-2026"),
    (["Where?"], "--list"),
    (["  ", "nvidia-2026"], "Type a question"),
    (["Where?", "nvidia-2024", "nvidia-2025", "nvidia-2026"], "two")])
def test_a_mistake_is_explained_before_anything_is_loaded(app, monkeypatch, words, problem):
    monkeypatch.setattr(build_index, "build", lambda: pytest.fail("the models were loaded"))
    with pytest.raises(SystemExit) as stopped:
        ask.main(words)
    assert problem in str(stopped.value)


def test_check_only_looks_for_mistakes(app, monkeypatch, capsys):
    monkeypatch.setattr(build_index, "build", lambda: pytest.fail("the models were loaded"))
    ask.main(["--check", "Where?", "nvidia-2026"])
    assert capsys.readouterr().out == ""


def test_list_shows_the_reports(app, monkeypatch, capsys):
    monkeypatch.setattr(build_index, "build", lambda: pytest.fail("the models were loaded"))
    ask.main(["--list"])
    shown = capsys.readouterr().out
    assert all(report.id in shown for report in load_reports())


def test_it_says_when_qwen_is_not_running(app):
    with pytest.raises(SystemExit, match="scripts/ask.sh"):
        app.run("Where are the factories?", "nvidia-2026", mode="loading")


def test_it_says_when_a_copy_goes_to_langfuse_and_waits_for_it(app, monkeypatch, capsys):
    app.langfuse = FakeLangfuse()
    monkeypatch.setattr(traces.Traces, "_send", lambda self, id, answer: None)
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1]",))
    shown = capsys.readouterr().out
    assert shown.index("sent to Langfuse") < shown.index("In Taiwan.")  # said before it happens
    assert app.langfuse.flushed


def test_a_question_that_fails_still_waits_for_langfuse(app):
    """An earlier step may have been queued."""
    app.langfuse = FakeLangfuse()
    with pytest.raises(SystemExit):
        app.run("Where are the factories?", "nvidia-2026", mode="stream_error", words=())
    assert app.langfuse.flushed


def test_without_keys_nothing_is_said_about_langfuse(app, capsys):
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1]",))
    assert "Langfuse" not in capsys.readouterr().out


def test_half_the_keys_does_not_stop_an_answer(app, monkeypatch, capsys):
    def half():
        raise ValueError("LANGFUSE_SECRET_KEY is missing from .env")
    monkeypatch.setattr(traces, "connect", half)
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1]",))
    shown = capsys.readouterr().out
    assert "LANGFUSE_SECRET_KEY is missing" in shown and "In Taiwan." in shown


def test_each_index_has_its_own_folder_of_records(app):
    """Reports get new numbers when the index is built again, so its records must not be mixed with the old ones."""
    app.run("Where are the factories?", "nvidia-2026", words=("In Taiwan. [1]",))
    [record] = app.folder.rglob("*.json")
    assert record.parent == app.folder / "index-abc-1"
