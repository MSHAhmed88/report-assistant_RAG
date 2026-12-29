"""What the page can do: list, add and remove reports, ask, and stop. There is no Gradio here, so it can be tested
without a browser.
"""
import logging
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool

from rag.answer import Answer, Assistant, Source
from rag.index import ReportIndex
from rag.ingest import ReportError
from rag.keywords import Report
from rag.traces import Traces
from shared.llm_client import LLMClient, LLMError

STOPPED = "Stopped."
DETAILS = "The details are in the window where the app was started."
MOST = 2  # one report, or two to compare, because nothing else has been tested
FIRST_YEAR = 1900
log = logging.getLogger(__name__)


class Stopped(LLMError):
    """The user pressed Stop."""

    def __init__(self):
        super().__init__("You stopped this answer.")


class StoppableClient(LLMClient):
    """Can be stopped from another thread, even while Qwen has sent nothing yet.

    Hanging up is what makes Qwen stop. It notices only once it has read the whole prompt, so the next question may have to
    wait for that. Reading in smaller batches (-b 128) would shorten the wait, but it changed the wording of 2 answers in 20,
    and the published results were measured without it.
    """

    def __init__(self, server_url: str):
        super().__init__(server_url)
        self._stopped = threading.Event()
        self._changing = threading.Lock()
        self._line: socket.socket | None = None  # the connection to Qwen that is in use

    def restart(self) -> None:
        """Forget an earlier stop. Call this before each question."""
        self._stopped.clear()

    def stop(self) -> None:
        with self._changing:
            self._stopped.set()
            if self._line is not None:
                try:
                    # Not close(), which wouldn't wake the thread that is waiting for Qwen
                    self._line.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # the reply ended at the same moment

    def _post(self, url: str, **options) -> requests.Response:
        # requests gives us nothing to hang up on until a reply begins, and while Qwen is busy that can take 25 seconds
        with requests.Session() as session:
            session.mount("http://", _Listed(self._opened))
            return session.post(url, **options)

    def _opened(self, line: socket.socket) -> None:
        with self._changing:
            if self._stopped.is_set():
                raise Stopped
            self._line = line

    @contextmanager
    def _connect(self, path: str, body: dict) -> Iterator[requests.Response]:
        if self._stopped.is_set():
            raise Stopped
        try:
            with super()._connect(path, body) as response:
                yield response
        except LLMError as error:
            if self._stopped.is_set():
                raise Stopped from error
            raise
        finally:
            with self._changing:
                self._line = None


class _Listed(HTTPAdapter):
    """Tells opened about each connection it makes, as soon as it is made."""

    def __init__(self, opened: Callable[[socket.socket], None]):
        super().__init__()

        class Connection(HTTPConnection):
            def connect(self) -> None:
                super().connect()
                opened(self.sock)

        class Pool(HTTPConnectionPool):
            ConnectionCls = Connection
        self.poolmanager.pool_classes_by_scheme = {"http": Pool}


@dataclass(frozen=True)
class View:
    """What the page should show at one moment."""
    searched: list[Report] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    text: str = ""
    answer: Answer | None = None  # once it is finished and checked
    notice: str = ""  # a problem to tell the user about
    busy: bool = False
    after_stop: bool = False  # the question before this one was stopped, so Qwen may still be reading it


class ReportApp:
    def __init__(self, index: ReportIndex, client: StoppableClient, traces: Traces):
        self.assistant = Assistant(index, client, traces)
        self.index = index
        self.client = client
        self._stopped = False  # whether the last question was stopped before its first word
        self._message = ""  # from work in the background, for status()

    def reports(self) -> list[Report]:
        return self.index.reports()

    def add(self, pdf: Path, company: str, year: str) -> str:
        """Add a report and say so. Raises ReportError if it can't be added."""
        company, year = " ".join(company.split()), year.strip()
        if not company:
            raise ReportError("Type the company's name.")
        if not re.fullmatch("[0-9]{4}", year) or not FIRST_YEAR <= int(year) <= date.today().year + 1:
            raise ReportError("Type the report's year, such as 2026.")
        # One spelling for each company, because a question about one company leaves its name out of the search
        company = next((report.company for report in self.reports() if report.company.casefold() == company.casefold()), company)
        if any((report.company, report.year) == (company, int(year)) for report in self.reports()):
            raise ReportError(f"{company} {year} is already here. Remove it first if you want to replace it.")
        try:
            report = self.index.add(pdf, company, int(year))
        except ReportError:
            raise
        except OSError as error:
            raise ReportError(f"The report could not be saved: {error.strerror or error}") from error
        except Exception as error:  # SQLite, ChromaDB and the small models have errors of their own
            log.exception("Adding a report failed")
            raise ReportError(f"The report could not be added. {DETAILS}") from error
        empty = report.pages - self.index.passages.pages_with_text(report.id)
        note = f" {empty} of them {'has' if empty == 1 else 'have'} no text that can be searched." if empty else ""
        return f"Added {report.company} {report.year}: {report.pages} pages.{note}"

    def remove(self, report_id: int) -> None:
        """Returns once the report has left the list. Its copies in Langfuse are deleted in the background."""
        report = next((report for report in self.reports() if report.id == report_id), None)
        if report is None:
            return
        self._message = ""  # about an earlier removal

        def work() -> str | None:
            try:
                return self.assistant.remove(report_id)
            except Exception as error:
                log.exception("Removing a report failed")
                reason = getattr(error, "strerror", None) or type(error).__name__
                if any(left.id == report_id for left in self.reports()):
                    return f"{report.company} {report.year} could not be removed: {reason}"
                return (f"{report.company} {report.year} is gone from the list, but clearing up after it failed: {reason}. "
                        "It will be finished when the app next starts.")
        thread = self._in_background(work)
        while thread.is_alive() and any(left.id == report_id for left in self.reports()):
            time.sleep(0.05)

    def tidy_up(self) -> None:
        """Finish old removals in the background. Call this when the app starts."""
        def work() -> str | None:
            try:
                return self.assistant.tidy_up()
            except Exception as error:
                log.exception("Tidying up failed")
                return f"Old records could not be cleared: {getattr(error, 'strerror', None) or type(error).__name__}"
        self._in_background(work)

    def _in_background(self, work: Callable[[], str | None]) -> threading.Thread:
        def run() -> None:
            self._message = work() or self._message  # a problem stays until the user has had time to see it
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def ask(self, question: str, report_ids: list[int]) -> Iterator[View]:
        """Answer from the ticked reports, with a new view whenever there is something more to show."""
        ticked = set(report_ids)
        searched = [report for report in self.reports() if report.id in ticked]  # a company's reports are in order of year
        problem = ("Tick a report first." if not ticked else
                   "Tick one report, or two to compare them." if len(ticked) > MOST else
                   # Answering from the one that is left would look like a comparison
                   "One of the reports you ticked has been removed. Please choose again." if len(searched) < len(ticked) else
                   "Type a question first." if not question.strip() else "")
        if problem:
            yield View(notice=problem)
            return

        self.client.restart()
        view = View(searched, busy=True, after_stop=self._stopped)
        self._stopped = False
        yield view
        try:
            for part in self.assistant.ask(question.strip(), [report.id for report in searched]):
                if isinstance(part, list):
                    view = replace(view, sources=part)
                elif isinstance(part, Answer):
                    view = replace(view, text=part.text, answer=part, busy=False)
                else:
                    view = replace(view, text=view.text + part)
                yield view
        except Stopped:
            self._stopped = bool(view.sources)
            yield replace(view, busy=False, notice=STOPPED)
        except (ReportError, LLMError) as error:
            yield replace(view, busy=False, notice=str(error))
        except Exception:  # a fault here must not leave the page waiting for ever
            log.exception("A question failed")
            yield replace(view, busy=False, notice=f"Something went wrong. {DETAILS}")

    def stop(self) -> None:
        self.client.stop()

    def status(self) -> str:
        """Whether Qwen can answer, and anything the user should know about work in the background."""
        qwen = "Qwen is connected." if self.client.is_ready() else "Qwen isn't connected. Close the app, then start it again."
        return f"{qwen}\n\n{self._message}".strip()

    def close(self) -> None:
        self.stop()
        if self.assistant.traces.client:
            self.assistant.traces.client.flush()  # copies are sent in the background, and would be lost
