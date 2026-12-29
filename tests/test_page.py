import gradio as gr
import pytest

from rag.app import ReportApp, StoppableClient
from rag.index import ReportIndex
from rag.page import Page, build_page
from rag.traces import Traces
from tests.fake_embedder import FakeEmbedder
from tests.fake_qwen import FakeQwen
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf
from tests.test_app import NOBODY, PAGES, QUESTION


@pytest.fixture
def make(tmp_path):
    def start(url=NOBODY, reports=("2025",)):
        app = ReportApp(ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker()), StoppableClient(url), Traces(tmp_path / "traces", None))
        for year in reports:
            app.add(make_pdf(tmp_path / f"{year}.pdf", [f"{year}. {page}" for page in PAGES]), "Acme", year)
        return Page(app), [report.id for report in app.reports()]
    return start


def value(update):
    return update["value"] if isinstance(update, dict) else update


def ask(make, words=("High", " [1].")):
    with FakeQwen(words=words) as qwen:
        page, ids = make(qwen.url)
        return list(page.ask(QUESTION, ids))


# ---------- how it is connected ----------

def test_nothing_on_the_page_is_open_to_other_programs(make):
    page, _ = make()
    built = build_page(page.app, False)
    assert built.get_api_info() == {"named_endpoints": {}, "unnamed_endpoints": {}}
    assert len(built.fns) >= 8 and all(event.api_visibility == "private" for event in built.fns.values())


def test_asking_adding_and_removing_take_turns_but_stop_does_not_wait(make):
    page, _ = make()
    events = {event.fn.__name__: event for event in build_page(page.app, False).fns.values() if event.fn}
    assert {events[name].concurrency_id for name in ("ask", "add", "remove")} == {"qwen"}
    assert not events["stop"].queue


def test_enter_and_the_button_cannot_ask_twice(make):
    page, _ = make()
    asking = [event for event in build_page(page.app, False).fns.values() if event.fn and event.fn.__name__ == "ask"]
    assert len(asking) == 1 and len(asking[0].targets) == 2 and asking[0].trigger_mode == "once"


@pytest.mark.parametrize("name, note", [("ask", "notice"), ("add", "add_note"), ("remove", "remove_note")])
def test_whatever_has_to_wait_says_so(make, name, note):
    page, ids = make()
    built = build_page(page.app, False)
    [says] = [event for event in built.fns.values() if event.fn and event.fn.__name__ == f"{name}_waits"]
    assert not says.queue  # or it would have to wait as well
    assert getattr(page, f"{name}_waits")() == {note: gr.skip()}  # nothing is going on
    asking = page.ask(QUESTION, ids)
    next(asking)
    assert "Waiting for an answer to finish" in value(getattr(page, f"{name}_waits")()[note])
    asking.close()  # as when its tab is closed
    assert getattr(page, f"{name}_waits")() == {note: gr.skip()}


def test_waiting_for_a_report_to_be_read(make, tmp_path):
    page, _ = make(reports=())
    adding = page.add(str(make_pdf(tmp_path / "new.pdf", PAGES)), "Acme", "2025")
    next(adding)
    assert "Waiting for a report to be read" in value(page.ask_waits()["notice"])
    list(adding)
    assert page.ask_waits() == {"notice": gr.skip()}


@pytest.mark.parametrize("sent, words", [(True, "are copied to Langfuse"), (False, "Everything stays on this PC")])
def test_the_page_says_whether_copies_are_sent(make, sent, words):
    page, _ = make()
    assert words in str(build_page(page.app, sent).get_config_file()["components"])


# ---------- asking ----------

def test_ask_and_stop_swap_while_busy(make):
    screens = ask(make)
    assert [(screen["ask"]["interactive"], screen["stop"]["interactive"]) for screen in screens] == (
        [(False, True)] * (len(screens) - 1) + [(True, False)])


def test_passages_are_drawn_once_so_that_an_opened_one_stays_open(make):
    first, second, *rest = ask(make)
    assert value(first["passages"]) == "" and "Passages found" in value(second["passages"])
    assert len(rest) > 1 and all("passages" not in screen for screen in rest)


def test_the_trace_comes_with_the_finished_answer(make):
    *before, last = ask(make)
    assert not before[0]["trace_box"]["visible"] and last["trace_box"]["visible"]
    assert "Closest passages" in value(last["trace"]) and 'href="/reports/' in value(last["answer"])


def test_a_mistake_leaves_the_last_answer_on_the_screen(make):
    page, ids = make()
    [screen] = page.ask("", ids)
    assert "Type a question first." in value(screen["notice"])
    assert not {"answer", "passages", "trace", "trace_box"} & set(screen)


def test_a_new_question_clears_the_last_notice(make):
    assert value(ask(make)[0]["notice"]) == ""


def test_passages_stay_when_qwen_is_not_running(make):
    page, ids = make()
    screens = list(page.ask(QUESTION, ids))
    assert "Could not connect to Qwen" in value(screens[-1]["notice"]) and "passages" not in screens[-1]
    assert "reading" not in value(screens[-1]["answer"])


def test_a_removed_report_leaves_the_list_when_it_is_noticed(make):
    page, [older, newer] = make(reports=("2024", "2025"))
    page.app.remove(older)
    [screen] = page.ask(QUESTION, [older, newer])
    assert "has been removed" in value(screen["notice"])
    assert screen["reports"]["choices"] == [("Acme 2025", newer)] and screen["reports"]["value"] == [newer]


# ---------- adding and removing ----------

def test_adding_clears_the_form_only_when_it_worked(make, tmp_path):
    page, _ = make(reports=())
    file = make_pdf(tmp_path / "new.pdf", PAGES)
    *_, wrong = page.add(str(file), "Acme", "soon")
    assert "such as 2026" in value(wrong["add_note"]) and file.exists() and not {"file", "company", "year"} & set(wrong)
    first, right = page.add(str(file), "Acme", "2025")
    assert "Reading the report" in value(first["add_note"]) and "Added Acme 2025" in value(right["add_note"])
    assert [value(right[part]) for part in ("file", "company", "year")] == [None, "", ""] and not file.exists()
    [(name, id)] = right["reports"]["choices"]
    assert name == "Acme 2025" and right["reports"]["value"] == [id]  # it is the only one, so it is the obvious choice


def test_adding_leaves_the_ticks_alone(make, tmp_path):
    """Reading takes a minute, and the user may have ticked something else since."""
    page, _ = make(reports=("2024",))
    *_, screen = page.add(str(make_pdf(tmp_path / "new.pdf", PAGES)), "Acme", "2025")
    assert len(screen["reports"]["choices"]) == 2 and "value" not in screen["reports"]


def test_a_question_that_had_to_wait_does_not_undo_a_tick(make):
    """It was asked while the first report was being read. That report was ticked when it was ready."""
    page, _ = make()
    [screen] = page.ask(QUESTION, [])
    assert "Tick a report first." in value(screen["notice"]) and "reports" not in screen


def test_adding_without_a_file_is_explained(make):
    page, _ = make(reports=())
    [screen] = page.add(None, "Acme", "2025")
    assert "Choose a PDF first." in value(screen["add_note"])


def test_the_add_button_waits_while_a_report_is_read(make, tmp_path):
    page, _ = make(reports=())
    first, last = page.add(str(make_pdf(tmp_path / "new.pdf", PAGES)), "Acme", "2025")
    assert not first["add"]["interactive"] and last["add"]["interactive"]


def test_removing_asks_first_and_names_the_report(make):
    page, [older, newer] = make(reports=("2024", "2025"))
    asked = page.ask_to_remove(older)
    assert "Remove Acme 2024?" in value(asked["remove_note"]) and asked["confirm"]["visible"] and asked["chosen"] == older
    assert len(page.app.reports()) == 2
    done = page.remove(asked["chosen"])
    lists = page.lists([older, newer])
    assert [report.id for report in page.app.reports()] == [newer] and "Removed Acme 2024." in value(done["remove_note"])
    assert not done["confirm"]["visible"] and lists["reports"]["value"] == [newer] and lists["removable"]["choices"] == [("Acme 2025", newer)]
    assert value(done["answer"]) == value(done["passages"]) == ""  # they may quote the report


def test_a_removal_that_had_to_wait_does_not_undo_a_tick(make):
    """The ticks are read once the removal is over, not when the button was clicked."""
    page, _ = make()
    events = {event.fn.__name__: event for event in build_page(page.app, False).fns.values() if event.fn}
    assert [part.elem_id for part in events["lists"].inputs] == ["reports"] and events["lists"].trigger_after == events["remove"]._id
    assert "reports" not in page.remove(None)


def test_a_failed_removal_does_not_say_removed(make, monkeypatch):
    page, [acme] = make()
    monkeypatch.setattr(page.app, "remove", lambda _: None)
    assert "Removed" not in value(page.remove(acme)["remove_note"])


def test_nothing_chosen_to_remove(make):
    page, _ = make()
    screen = page.ask_to_remove(None)
    assert "Choose a report first." in value(screen["remove_note"]) and not screen["confirm"]["visible"]


def test_an_empty_list_says_what_to_do(make):
    page, _ = make(reports=())
    assert "Add a report to begin." in value(page.load()["hint"]) and not page.load()["reports"]["visible"]
