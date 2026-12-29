import sqlite3
import threading
import time
from datetime import date

import pytest

from rag.app import ReportApp, StoppableClient, Stopped
from rag.index import ReportIndex
from rag.ingest import ReportError
from rag.traces import Traces
from shared.llm_client import Sampling
from tests.fake_embedder import FakeEmbedder
from tests.fake_qwen import FakeQwen
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf

FILLER = " The directors reviewed this matter during the year and will report on it again in the next one."
PAGES = [f"Net debt note {n}, about cyber risk and the sale of two factories." + FILLER for n in range(1, 6)]
QUESTION = "Is the cyber risk high?"
NOBODY = "http://127.0.0.1:9"  # nothing listens here


class SlowLangfuse:
    """Holds up every request to delete until it is allowed to answer."""
    def __init__(self):
        self.allowed, self.flushed, self.api = threading.Event(), 0, self
        self.trace = self

    def flush(self):
        self.flushed += 1

    def delete_multiple(self, trace_ids):
        assert self.allowed.wait(10)
        raise ConnectionError


def make(tmp_path, url=NOBODY, langfuse=None):
    index = ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker())
    return ReportApp(index, StoppableClient(url), Traces(tmp_path / "traces", langfuse))


def pdf(tmp_path, name="acme", pages=PAGES):
    return make_pdf(tmp_path / f"{name}.pdf", [f"{name}. {page}" if page else "" for page in pages])


def wait_until(true, seconds=5):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it never happened"
        time.sleep(0.02)


# ---------- adding ----------

@pytest.mark.parametrize("company, year, problem", [
    ("  ", "2026", "Type the company's name."),
    *[("Acme", year, "Type the report's year, such as 2026.")
      for year in ("", "soon", "1899", "20256", "-2025", "²⁰²⁵", str(date.today().year + 2))]])
def test_adding_needs_a_company_and_a_sensible_year(tmp_path, company, year, problem):
    app = make(tmp_path)
    with pytest.raises(ReportError) as error:
        app.add(pdf(tmp_path), company, year)
    assert str(error.value) == problem and app.reports() == []


def test_adding_says_what_was_added(tmp_path):
    app = make(tmp_path)
    assert app.add(pdf(tmp_path), "  Acme   Tools ", " 2025 ") == "Added Acme Tools 2025: 5 pages."
    assert [(report.company, report.year) for report in app.reports()] == [("Acme Tools", 2025)]


def test_the_same_company_and_year_is_refused(tmp_path):
    app = make(tmp_path)
    app.add(pdf(tmp_path), "Nvidia", "2026")
    with pytest.raises(ReportError) as error:
        app.add(pdf(tmp_path, "revised"), "NVIDIA", "2026")
    assert str(error.value) == "Nvidia 2026 is already here. Remove it first if you want to replace it."
    assert len(app.reports()) == 1


def test_a_known_company_keeps_its_spelling(tmp_path):
    app = make(tmp_path)
    app.add(pdf(tmp_path), "Nvidia", "2025")
    app.add(pdf(tmp_path, "newer"), " nvidia ", "2026")
    assert [report.company for report in app.reports()] == ["Nvidia", "Nvidia"]


@pytest.mark.parametrize("empty, said", [(1, "1 of them has no text that can be searched."),
                                         (2, "2 of them have no text that can be searched.")])
def test_pages_without_text_are_mentioned(tmp_path, empty, said):
    app = make(tmp_path)
    file = pdf(tmp_path, pages=[*PAGES[:4], *[""] * empty])
    assert app.add(file, "Acme", "2025") == f"Added Acme 2025: {4 + empty} pages. {said}"


def test_a_refused_pdf_says_why(tmp_path):
    app = make(tmp_path)
    with pytest.raises(ReportError, match="mostly pictures of text"):
        app.add(pdf(tmp_path, pages=["", "", ""]), "Acme", "2025")
    assert app.reports() == []


def test_a_full_disk_is_explained(tmp_path, monkeypatch):
    app = make(tmp_path)

    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr("rag.index.shutil.copyfile", full)
    with pytest.raises(ReportError, match="could not be saved: No space left on device"):
        app.add(pdf(tmp_path), "Acme", "2025")
    assert app.reports() == []


def test_an_unexpected_problem_is_explained(tmp_path, monkeypatch):
    """SQLite, ChromaDB and the small models each have their own errors, and none of them is an OSError."""
    app = make(tmp_path)

    def full(*_):
        raise sqlite3.OperationalError("database or disk is full")
    monkeypatch.setattr(app.index.passages, "add", full)
    with pytest.raises(ReportError, match="^The report could not be added. The details are in the window where the app was started.$"):
        app.add(pdf(tmp_path), "Acme", "2025")
    assert app.reports() == []


# ---------- removing ----------

def test_removing_returns_before_langfuse_answers(tmp_path):
    langfuse = SlowLangfuse()
    app = make(tmp_path, langfuse=langfuse)
    app.add(pdf(tmp_path), "Acme", "2025")
    [acme] = app.reports()
    app.assistant.traces._note({"a-copy": time.time()})  # a copy that Langfuse has to delete
    started = time.monotonic()
    app.remove(acme.id)
    assert time.monotonic() - started < 2 and app.reports() == [] and "Langfuse" not in app.status()
    langfuse.allowed.set()
    wait_until(lambda: "Langfuse still has copies of 1 question" in app.status())


def test_a_failed_removal_is_shown(tmp_path, monkeypatch):
    app = make(tmp_path)
    app.add(pdf(tmp_path), "Acme", "2025")
    [acme] = app.reports()

    def broken(*_):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(app.assistant.index, "remove", broken)
    app.remove(acme.id)
    wait_until(lambda: "Acme 2025 could not be removed: Input/output error" in app.status())
    assert app.reports() == [acme]


def test_a_problem_stays_until_the_next_removal(tmp_path, monkeypatch):
    app = make(tmp_path)
    app.add(pdf(tmp_path), "Acme", "2025")
    [acme] = app.reports()
    remove = app.assistant.remove

    def broken(*_):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(app.assistant, "remove", broken)
    app.remove(acme.id)
    wait_until(lambda: "could not be removed" in app.status())
    app._in_background(lambda: None).join()  # other work, with nothing to say
    assert "could not be removed" in app.status()
    monkeypatch.setattr(app.assistant, "remove", remove)
    app.remove(acme.id)
    assert app.reports() == [] and "could not be removed" not in app.status()


def test_removing_a_report_that_has_gone_does_nothing(tmp_path):
    app = make(tmp_path)
    app.remove(7)
    assert app.reports() == []


def test_starting_finishes_old_removals_without_waiting(tmp_path):
    langfuse = SlowLangfuse()
    app = make(tmp_path, langfuse=langfuse)
    app.assistant.traces._note({"a-copy": time.time()})
    started = time.monotonic()
    app.tidy_up()
    assert time.monotonic() - started < 1
    langfuse.allowed.set()
    wait_until(lambda: "Langfuse still has copies" in app.status())


def test_closing_sends_what_is_waiting(tmp_path):
    langfuse = SlowLangfuse()
    make(tmp_path, langfuse=langfuse).close()
    assert langfuse.flushed == 1
    make(tmp_path / "without").close()


# ---------- asking ----------

@pytest.fixture
def ready(tmp_path):
    """An app with two reports, for a given stand-in for Qwen."""
    def start(qwen):
        app = make(tmp_path, qwen if isinstance(qwen, str) else qwen.url)
        app.add(pdf(tmp_path), "Acme", "2025")
        app.add(pdf(tmp_path, "older"), "Acme", "2024")
        return app, [report.id for report in app.reports()]
    return start


def test_passages_come_before_the_answer(ready):
    with FakeQwen(words=("High", " [1].")) as qwen:
        app, [older, newer] = ready(qwen)
        views = list(app.ask(QUESTION, [newer]))
    assert views[0].busy and not views[0].sources and [report.year for report in views[0].searched] == [2025]
    assert views[1].busy and len(views[1].sources) == 3 and views[1].text == "" and views[1].answer is None
    assert [view.text for view in views[2:]] == ["High", "High [1].", "High [1]."]
    assert all(view.sources for view in views[1:])
    assert not views[-1].busy and views[-1].answer.checks.cited == [1] and views[-1].notice == ""


def test_a_comparison_goes_from_older_to_newer(ready):
    with FakeQwen(words=("High [1].",)) as qwen:
        app, [older, newer] = ready(qwen)
        last = list(app.ask(QUESTION, [newer, older]))[-1]
    assert [report.year for report in last.searched] == [2024, 2025]
    assert [source.report.year for source in last.sources] == [2024, 2024, 2025, 2025]


def test_only_one_or_two_reports(ready, tmp_path):
    with FakeQwen() as qwen:
        app, ids = ready(qwen)
        app.add(pdf(tmp_path, "third"), "Acme", "2023")
        [none] = app.ask(QUESTION, [])
        [three] = app.ask(QUESTION, [report.id for report in app.reports()])
        [blank] = app.ask("  ", ids)
    assert none.notice == "Tick a report first." and not none.busy
    assert three.notice == "Tick one report, or two to compare them."
    assert blank.notice == "Type a question first." and qwen.requests == []


def test_a_ticked_report_that_was_removed_is_noticed(ready):
    with FakeQwen() as qwen:
        app, [older, newer] = ready(qwen)
        app.remove(older)
        [view] = app.ask(QUESTION, [older, newer])
    assert view.notice == "One of the reports you ticked has been removed. Please choose again."
    assert qwen.requests == [] and not view.busy


def test_passages_stay_when_qwen_is_not_running(ready):
    app, [older, newer] = ready(NOBODY)
    last = list(app.ask(QUESTION, [newer]))[-1]
    assert len(last.sources) == 3 and "Could not connect to Qwen" in last.notice and not last.busy
    assert "isn't connected" in app.status()


def test_a_fault_in_the_code_does_not_leave_the_page_waiting(ready, monkeypatch):
    with FakeQwen() as qwen:
        app, [older, newer] = ready(qwen)

        def broken(*_):
            raise KeyError("secret detail")
        monkeypatch.setattr(app.assistant.index, "search", broken)
        last = list(app.ask(QUESTION, [newer]))[-1]
    assert not last.busy and last.notice.startswith("Something went wrong") and "secret" not in last.notice


# ---------- stopping ----------

def stop_when(app, views, ready):
    """Press Stop from another thread as soon as a view fits, and give the last view and how long it took to come."""
    pressed = None
    for view in views:
        if pressed is None and ready(view):
            pressed = time.monotonic()
            threading.Timer(0.2, app.stop).start()
    return view, time.monotonic() - pressed


def test_stop_before_the_first_word(ready):
    with FakeQwen(first_delay=8) as qwen:
        app, [older, newer] = ready(qwen)
        last, waited = stop_when(app, app.ask(QUESTION, [newer]), lambda view: view.sources)
    assert waited < 2 and last.notice == "Stopped." and len(last.sources) == 3
    assert not last.busy and last.answer is None


def test_stop_while_qwen_is_busy_with_something_else(ready):
    """It then sends nothing at all, not even the start of a reply."""
    with FakeQwen(words=("High [1].",), busy=4) as qwen:
        app, [_, newer] = ready(qwen)
        last, waited = stop_when(app, app.ask(QUESTION, [newer]), lambda view: view.sources)
        assert waited < 2 and last.notice == "Stopped." and last.sources and not last.busy


def test_stop_part_way_keeps_the_words_so_far(ready):
    with FakeQwen(words=("High",) + (" and rising",) * 100, delay=0.1) as qwen:
        app, [older, newer] = ready(qwen)
        last, waited = stop_when(app, app.ask(QUESTION, [newer]), lambda view: view.text)
    assert waited < 2 and last.text.startswith("High and rising") and last.text.count("rising") < 50
    assert last.answer.unfinished == "You stopped this answer." and not last.busy


def test_stop_during_the_second_look_keeps_the_refusal(ready):
    with FakeQwen(words=("The reports don't say.",), later=("word ",) * 100, delay=0.1) as qwen:
        app, [older, newer] = ready(qwen)
        views, seen = app.ask(QUESTION, [newer]), []
        threading.Thread(target=lambda: (wait_until(lambda: len(qwen.requests) == 2), time.sleep(0.3), app.stop())).start()
        started = time.monotonic()
        seen = list(views)
    assert time.monotonic() - started < 4 and seen[-1].text == "The reports don't say."
    assert seen[-1].answer.refused_by == "qwen" and seen[-1].answer.second_look.problem == "You stopped this answer."


def test_a_question_after_stop_is_answered_normally(ready):
    with FakeQwen(words=("High [1].",), first_delay=1) as qwen:
        app, [older, newer] = ready(qwen)
        stop_when(app, app.ask(QUESTION, [newer]), lambda view: view.sources)
        last = list(app.ask(QUESTION, [newer]))[-1]
    assert last.text == "High [1]." and last.notice == "" and last.answer.unfinished is None


def test_the_next_question_knows_that_qwen_may_still_be_reading(ready):
    with FakeQwen(words=("High [1].",), first_delay=1) as qwen:
        app, [older, newer] = ready(qwen)
        stop_when(app, app.ask(QUESTION, [newer]), lambda view: view.sources)
        [*_, wrong] = app.ask("", [newer])  # a mistake in between changes nothing
        after_stop, later = list(app.ask(QUESTION, [newer])), list(app.ask(QUESTION, [newer]))
    assert not wrong.after_stop and all(view.after_stop for view in after_stop) and not any(view.after_stop for view in later)


def test_stop_as_the_reply_ends_does_nothing():
    class Ended:
        def __init__(self, error):
            self.raw, self.error = self, error

        def shutdown(self):
            raise self.error
    client = StoppableClient(NOBODY)
    for error in (ValueError("ended"), RuntimeError("released"), OSError("not connected")):
        client._response = Ended(error)
        client.stop()


def test_stop_between_two_requests_prevents_the_next():
    with FakeQwen() as qwen:
        client = StoppableClient(qwen.url)
        client.stop()
        with pytest.raises(Stopped):
            list(client.stream_chat([{"role": "user", "content": "hi"}], Sampling(0, 1, 0), 5))
        assert qwen.requests == []
        client.restart()
        assert "".join(client.stream_chat([{"role": "user", "content": "hi"}], Sampling(0, 1, 0), 5)) == "Hello from fake Qwen."
