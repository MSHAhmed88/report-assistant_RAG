import signal
import socket
import subprocess
import sys

import pytest
import requests
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag.app import ReportApp, StoppableClient
from rag.index import ReportIndex
from rag.ingest import ReportError
from rag.server import ADDRESS, UPLOADS, Server, build_server, check_port, lock, open_app
from rag.traces import Traces
from tests.fake_embedder import FakeEmbedder
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf
from tests.test_app import NOBODY, PAGES, SlowLangfuse

JOIN = "/gradio_api/queue/join"
UPLOAD = "/gradio_api/upload"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "uploads"))
    app = ReportApp(ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker()), StoppableClient(NOBODY), Traces(tmp_path / "traces", None))
    app.add(make_pdf(tmp_path / "acme.pdf", PAGES), "Acme", "2025")
    return app


@pytest.fixture
def browser(app):
    with TestClient(build_server(app, False), base_url="http://localhost:7861") as client:
        yield client


def test_the_page_opens(browser):
    page = browser.get("/")
    assert page.status_code == 200 and "Report Assistant" in page.text


def test_a_report_opens_in_the_browser(browser, app):
    [acme] = app.reports()
    reply = browser.get(f"/reports/{acme.id}.pdf")
    assert reply.status_code == 200 and reply.content.startswith(b"%PDF") and reply.headers["content-type"] == "application/pdf"
    assert reply.headers["content-disposition"].startswith("inline") and reply.headers["x-content-type-options"] == "nosniff"
    assert reply.headers["cross-origin-resource-policy"] == "same-origin"


@pytest.mark.parametrize("path", ["99.pdf", "0.pdf", "-1.pdf", "..%2Findex%2Freports.db", "%2Fetc%2Fpasswd.pdf", "1.pdf%2F..%2F..%2Findex%2Freports.db", "one.pdf"])
def test_only_saved_reports_are_served(browser, path):
    reply = browser.get(f"/reports/{path}")
    assert reply.status_code in (404, 422) and b"SQLite" not in reply.content and b"root:" not in reply.content


def test_a_removed_report_is_not_served(browser, app, tmp_path):
    [acme] = app.reports()
    app.remove(acme.id)
    (tmp_path / "data" / "documents" / f"{acme.id}.pdf").write_bytes(b"%PDF left behind")
    assert browser.get(f"/reports/{acme.id}.pdf").status_code == 404


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_there_is_no_api_to_browse(browser, path):
    assert "swagger" not in (reply := browser.get(path)).text.lower() and reply.status_code == 404


def test_the_browser_keeps_no_history_of_its_own(browser):
    """Gradio would keep every question and answer in the browser, where removing a report couldn't delete them."""
    assert browser.get("/config").json()["run_history"] is False
    assert browser.get("/gradio_api/runs").status_code == 404


@pytest.mark.parametrize("host, status", [("evil.example", 400), ("evil.example:7861", 400), ("localhost:7861", 200), ("127.0.0.1:7861", 200)])
def test_other_host_names_are_refused(browser, host, status):
    assert browser.get("/", headers={"Host": host}).status_code == status


@pytest.mark.parametrize("origin", ["https://evil.example", "http://localhost.evil.example:7861", "http://localhost:3000", "null"])
def test_other_websites_are_refused(browser, tmp_path, origin):
    ask = browser.post(JOIN, json={"data": [], "fn_index": 0, "session_hash": "a"}, headers={"Origin": origin})
    upload = browser.post(UPLOAD, files={"files": ("x.pdf", b"%PDF")}, headers={"Origin": origin})
    assert (ask.status_code, upload.status_code) == (403, 403) and not list((tmp_path / "uploads").rglob("x.pdf"))


@pytest.mark.parametrize("headers", [{"Origin": "http://localhost:7861"}, {}])
def test_the_page_itself_may_upload(browser, headers):
    assert browser.post(UPLOAD, files={"files": ("x.pdf", b"%PDF")}, headers=headers).status_code == 200


def test_the_app_runs_once_per_folder(tmp_path):
    held = lock(tmp_path)
    with pytest.raises(ReportError) as error:
        lock(tmp_path)
    assert str(error.value) == "Report Assistant is already running. Open http://localhost:7861"
    held.close()
    lock(tmp_path).close()


def test_a_taken_port_is_explained():
    with socket.create_server(("127.0.0.1", 0)) as other:
        with pytest.raises(ReportError, match="Another program is using port"):
            check_port(other.getsockname()[1])
    check_port(0)


def test_opening_empties_the_uploads_and_keeps_the_reports(tmp_path, monkeypatch):
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    for name in (UPLOADS, "uploads"):
        (tmp_path / name / "abc").mkdir(parents=True)
        (tmp_path / name / "abc" / "old.pdf").write_bytes(b"%PDF")
    app = open_app(tmp_path, None, FakeEmbedder(), FakeReranker())
    assert not list((tmp_path / UPLOADS).rglob("*.pdf"))
    assert (tmp_path / "uploads" / "abc" / "old.pdf").exists()  # the user's own, if they chose a folder that they already use
    app.add(make_pdf(tmp_path / "acme.pdf", PAGES), "Acme", "2025")
    assert [report.company for report in open_app(tmp_path, None, FakeEmbedder(), FakeReranker()).reports()] == ["Acme"]


def test_the_address_is_shown_once_the_page_can_be_opened(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as spare:
        port = spare.getsockname()[1]
    server = Server(uvicorn.Config(FastAPI(), host="127.0.0.1", port=port, log_level="warning"))

    def show(text, **_):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()  # fails if nothing is listening yet
        said.append(text)
        server.should_exit = True
    said = []
    monkeypatch.setattr("builtins.print", show)
    server.run()
    assert len(said) == 2 and ADDRESS in said[0] and said[1].startswith("Closing")


OPEN_TAB = """
import sys
import gradio as gr
from fastapi import FastAPI
from rag.server import serve
with gr.Blocks() as page:
    pass
serve(gr.mount_gradio_app(FastAPI(), page, path="/"), int(sys.argv[1]))
"""


def test_closing_with_a_tab_open_does_not_look_like_a_crash():
    with socket.create_server(("127.0.0.1", 0)) as spare:
        port = spare.getsockname()[1]
    program = subprocess.Popen([sys.executable, "-c", OPEN_TAB, str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert "ready" in program.stdout.readline() and "Ctrl+C" in program.stdout.readline()
        # The connection that Gradio's page keeps open for as long as its tab is
        with requests.get(f"http://127.0.0.1:{port}/gradio_api/heartbeat/tab", stream=True, timeout=5) as tab:
            assert tab.raw.read(5)  # not iter_content, which hangs up as soon as it is thrown away
            program.send_signal(signal.SIGINT)  # what Ctrl+C sends
            said, _ = program.communicate(timeout=15)
    finally:
        program.kill()
    assert program.returncode == 0 and said == "Closing. If a report is being added, that is finished first.\n"


def test_starting_tidies_up_and_closing_sends_what_is_waiting(app, monkeypatch):
    langfuse, tidied = SlowLangfuse(), []
    app.assistant.traces.client = langfuse
    monkeypatch.setattr(app, "tidy_up", lambda: tidied.append(True))
    with TestClient(build_server(app, True), base_url="http://localhost:7861"):
        assert tidied and langfuse.flushed == 0
    assert langfuse.flushed == 1
