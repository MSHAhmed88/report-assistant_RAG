"""The page: its layout in Gradio, and what each button changes. What the page can do is in app.py, its HTML in show.py."""
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial, wraps
from inspect import isgeneratorfunction
from pathlib import Path

# Must be set before gradio is imported: otherwise it reports how it is used to its makers.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from rag import show
from rag.app import ReportApp
from rag.ingest import ReportError
from rag.keywords import Report

Screen = dict[str, object]  # the parts of the page to change, by name. Any other part stays as it is

SENT = "Questions, the passages found and answers are copied to Langfuse. Whole reports stay on this PC."
NOT_SENT = "Everything stays on this PC."
CHECK_IT = "Qwen makes mistakes, so check the page it cites. This isn't investment advice."


class Page:
    """What each button changes on the page."""

    def __init__(self, app: ReportApp):
        self.app = app
        self._doing = ""  # what anyone who asks for something now has to wait for

    def load(self) -> Screen:
        return {**self.lists([]), **self.status()}

    def status(self) -> Screen:
        return {"status": show.message(self.app.status())}

    @contextmanager
    def _busy(self, doing: str) -> Iterator[None]:
        self._doing = doing
        try:
            yield
        finally:
            self._doing = ""

    def _waits(self) -> object:
        return show.message(f"Waiting for {self._doing}. Yours comes next.") if self._doing else gr.skip()

    def ask_waits(self) -> Screen:
        return {"notice": self._waits()}

    def add_waits(self) -> Screen:
        return {"add_note": self._waits()}

    def remove_waits(self) -> Screen:
        return {"remove_note": self._waits()}

    def ask(self, question: str, ticked: list[int]) -> Iterator[Screen]:
        with self._busy("an answer to finish"):
            yield from self._ask(question, ticked)

    def _ask(self, question: str, ticked: list[int]) -> Iterator[Screen]:
        drawn = False
        for number, view in enumerate(self.app.ask(question, ticked)):
            screen = {"notice": show.notice(view.notice), "ask": gr.update(interactive=not view.busy), "stop": gr.update(interactive=view.busy)}
            if not view.searched:  # a mistake, so the last answer stays
                gone = set(ticked or []) - {report.id for report in self.app.reports()}
                yield {**screen, **(self.lists(ticked) if gone else {})}
                return
            screen["answer"] = show.answer(view, question)
            if number == 0:
                screen |= {"passages": "", "trace": "", "trace_box": gr.update(visible=False)}
            elif view.sources and not drawn:  # only once, or a passage that the reader has opened would close again
                drawn, screen["passages"] = True, show.passages(view.sources)
            if view.answer:
                screen |= {"trace": show.trace(view), "trace_box": gr.update(visible=True)}
            yield screen

    def stop(self) -> None:
        self.app.stop()

    def add(self, file: str | None, company: str, year: str) -> Iterator[Screen]:
        with self._busy("a report to be read"):
            yield from self._add(file, company, year)

    def _add(self, file: str | None, company: str, year: str) -> Iterator[Screen]:
        if not file:
            yield {"add_note": show.notice("Choose a PDF first.")}
            return
        yield {"add_note": show.message("Reading the report. This takes about a minute for 130 pages."), "add": gr.update(interactive=False)}
        ready = {"add": gr.update(interactive=True)}
        before = {report.id for report in self.app.reports()}
        try:
            said = self.app.add(Path(file), company, year)
        except ReportError as error:  # the form keeps what was typed, so that it can be put right
            yield {**ready, "add_note": show.notice(str(error))}
            return
        Path(file).unlink(missing_ok=True)  # the page's own copy of the upload. The app has saved another
        # The first report is ticked for the user. After that the ticks are theirs, and may have changed while this one was read
        ticks = None if before else [report.id for report in self.app.reports()]
        yield {**ready, "add_note": show.message(said), "file": None, "company": "", "year": "", **self.lists(ticks)}

    def ask_to_remove(self, report_id: int | None) -> Screen:
        report = self._report(report_id)
        if report is None:
            return {"remove_note": show.notice("Choose a report first."), "confirm": gr.update(visible=False), "chosen": None}
        return {"remove_note": show.message(f"Remove {_name(report)}? The saved questions about it are deleted too. Your own copy of the PDF isn't touched."),
                "confirm": gr.update(visible=True), "chosen": report_id}

    def cancel(self) -> Screen:
        return {"remove_note": "", "confirm": gr.update(visible=False), "chosen": None}

    def remove(self, report_id: int | None) -> Screen:
        """The lists are updated right after this, by an event that reads the ticks as they are by then."""
        report = self._report(report_id)
        if report:
            with self._busy("a report to be removed"):
                self.app.remove(report_id)
        gone = report and not self._report(report_id)  # if it isn't, the status says why
        return {**self.cancel(), "remove_note": show.message(f"Removed {_name(report)}.") if gone else "", **self.status(),
                # The answer on the screen may quote the report
                "answer": "", "passages": "", "trace": "", "trace_box": gr.update(visible=False)}

    def _report(self, report_id: int | None) -> Report | None:
        return next((report for report in self.app.reports() if report.id == report_id), None)

    def lists(self, ticked: list[int] | None) -> Screen:
        """The reports to choose from. With None, the ticks on the page stay as they are."""
        choices = [(_name(report), report.id) for report in self.app.reports()]
        there = {id for _, id in choices}
        value = {} if ticked is None else {"value": [id for id in ticked if id in there]}
        return {"reports": gr.update(choices=choices, visible=bool(choices), **value),
                "removable": gr.update(choices=choices, value=None),
                "hint": "" if choices else show.message("Add a report to begin.")}


def _name(report: Report) -> str:
    return f"{report.company} {report.year}"


def build_page(app: ReportApp, copies_sent: bool) -> gr.Blocks:
    """Lay out the page and connect each button. The looks are in style.css, which finds the parts by their elem_id."""
    page = Page(app)
    with gr.Blocks(title="Report Assistant", fill_width=True) as blocks:
        with gr.Sidebar(width=300, elem_id="sidebar"):
            gr.Markdown("# Report Assistant")
            hint = gr.HTML(elem_id="hint")
            reports = gr.CheckboxGroup([], label="Tick a report, or two to compare", visible=False, elem_id="reports")
            with gr.Accordion("Add a report", open=False, elem_id="add-report"):
                file = gr.File(label="PDF", file_types=[".pdf"], height=110, elem_id="pdf")
                company = gr.Textbox(label="Company", placeholder="Its short name, such as Microsoft", max_length=60)
                year = gr.Textbox(label="Year of the report", placeholder="Such as 2026", max_length=4)
                add = gr.Button("Add", elem_id="add")
                add_note = gr.HTML(elem_id="add-note")
            with gr.Accordion("Remove a report", open=False, elem_id="remove-report"):
                removable = gr.Dropdown([], label="Report", elem_id="removable")
                ask_to_remove = gr.Button("Remove", elem_id="remove")
                remove_note = gr.HTML(elem_id="remove-note")
                chosen = gr.State(None)  # the report that "Remove?" is about
                with gr.Row(visible=False, elem_id="confirm") as confirm:
                    remove = gr.Button("Yes, remove it", size="sm", min_width=60, elem_id="confirm-remove")
                    cancel = gr.Button("Cancel", size="sm", min_width=60)
            status = gr.HTML(elem_id="status")
        with gr.Column(elem_id="main"):
            with gr.Group(elem_id="composer"):
                question = gr.Textbox(placeholder="What would you like to know?", label="Question", show_label=False, container=False,
                                      lines=1, max_lines=4, max_length=500, autofocus=True, elem_id="question")
                # Only the one that can be used is shown: Ask, or Stop while Qwen is answering
                ask = gr.Button("Ask", variant="primary", elem_id="ask", scale=0, min_width=72)
                stop = gr.Button("Stop", interactive=False, elem_id="stop", scale=0, min_width=72)
            notice = gr.HTML(elem_id="notice")
            answer = gr.HTML(elem_id="answer")
            passages = gr.HTML(elem_id="passages")
            with gr.Accordion("How this answer was found", open=False, visible=False, elem_id="trace-box") as trace_box:
                trace = gr.HTML(elem_id="trace")
            gr.Markdown(f"{SENT if copies_sent else NOT_SENT} {CHECK_IT}", elem_id="footer")

        parts = {"hint": hint, "reports": reports, "file": file, "company": company, "year": year, "add": add, "add_note": add_note,
                 "removable": removable, "remove_note": remove_note, "chosen": chosen, "confirm": confirm, "status": status, "ask": ask,
                 "stop": stop, "notice": notice, "answer": answer, "passages": passages, "trace_box": trace_box, "trace": trace}

        def connect(event: Callable, action: Callable, inputs: list | None = None, **options) -> gr.events.Dependency:
            """Private, because otherwise Gradio offers every button to other programs as well."""
            return event(_with_parts(action, parts), inputs, list(parts.values()), api_visibility="private", show_progress="hidden", **options)

        # One shared lane, so that reading a report and answering never compete for the processor, and never overlap a removal
        lane = {"concurrency_id": "qwen", "concurrency_limit": 1}
        # Enter and the button are one event, or using both would ask twice
        ask_it = partial(gr.on, [ask.click, question.submit], trigger_mode="once")
        # Each has a partner outside the lane, which says at once if it has to wait
        connect(ask_it, page.ask_waits, queue=False)
        connect(ask_it, page.ask, [question, reports], **lane)
        connect(add.click, page.add_waits, queue=False)
        connect(add.click, page.add, [file, company, year], **lane)
        connect(remove.click, page.remove_waits, queue=False)
        removed = connect(remove.click, page.remove, [chosen], **lane)
        connect(removed.then, page.lists, [reports])
        connect(ask_to_remove.click, page.ask_to_remove, [removable])
        connect(cancel.click, page.cancel)
        connect(blocks.load, page.load)
        connect(gr.Timer(10).tick, page.status)
        stop.click(page.stop, None, None, queue=False, api_visibility="private")
    return blocks


def _with_parts(action: Callable, parts: dict) -> Callable:
    """The same action, giving Gradio its own parts in place of their names."""
    def named(screen: Screen) -> dict:
        return {parts[name]: value for name, value in screen.items()}

    @wraps(action)
    def once(*inputs):
        return named(action(*inputs))

    @wraps(action)
    def in_steps(*inputs):
        for screen in action(*inputs):
            yield named(screen)
    return in_steps if isgeneratorfunction(action) else once


# System fonts, because Gradio's own theme downloads its fonts from Google.
LOOKS = {"theme": gr.themes.Base(primary_hue="neutral", neutral_hue="neutral", font=["system-ui", "sans-serif"], font_mono=["ui-monospace", "monospace"]),
         "css_paths": Path(__file__).with_name("style.css"), "footer_links": []}
