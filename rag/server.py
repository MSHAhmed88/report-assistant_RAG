"""Runs the page, and serves the PDFs that citations open. Start it with scripts/start_app.sh

Only this PC can reach it. A web browser does run other websites on this PC, though, so requests from them are refused.
"""
import fcntl
import logging
import os
import shutil
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from typing import IO

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from langfuse import Langfuse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from rag import traces
from rag.app import ReportApp, StoppableClient
from rag.index import ReportIndex
from rag.ingest import ReportError
from rag.page import LOOKS, build_page

QWEN = "http://127.0.0.1:8081"
HOST, PORT = "127.0.0.1", 7861  # Local AI Studio uses 7860
ADDRESS = f"http://localhost:{PORT}"
# In Ubuntu, not in the project's folder, because saving is several seconds slower on the Windows drive
DATA = "~/report-assistant-data"
LARGEST_PDF = "100mb"
UPLOADS = ".report-assistant-uploads"  # emptied at every start, so its name must not be one that the user might have


class SamePageOnly:
    """Refuses anything another website tries to send, such as an upload. A browser always says which site a request is from."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = dict(scope["headers"])
            origin = headers.get(b"origin")
            if origin is not None and origin != b"http://" + headers.get(b"host", b"") and scope.get("method") not in ("GET", "HEAD"):
                await PlainTextResponse("Only the page itself may do this.", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


class Server(uvicorn.Server):
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets)
        if self.started:  # only now can a browser reach it
            print(f"Report Assistant is ready. Open {ADDRESS}\nTo close it, press Ctrl+C here.", flush=True)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        print("Closing. If a report is being added, that is finished first.", flush=True)
        # Any tab that is still open is cut off, and each one would be reported here as if the app had crashed
        logging.getLogger("uvicorn.error").setLevel(logging.CRITICAL)
        await super().shutdown(sockets)


def serve(server: FastAPI, port: int) -> None:
    try:
        # Without the limit, closing would wait for every browser tab that is still open
        Server(uvicorn.Config(server, host=HOST, port=port, log_level="warning", timeout_graceful_shutdown=2)).run()
    except KeyboardInterrupt:
        pass  # Ctrl+C is how it is meant to be closed


def build_server(app: ReportApp, copies_sent: bool) -> FastAPI:
    @asynccontextmanager
    async def running(_: FastAPI):
        app.tidy_up()
        yield
        app.close()

    server = FastAPI(lifespan=running, docs_url=None, redoc_url=None, openapi_url=None)
    server.add_middleware(SamePageOnly)
    # Without this, a website could give its own name this PC's address, and then count as the same site
    server.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @server.get("/reports/{report_id}.pdf")
    def open_report(report_id: int) -> FileResponse:
        report = next((report for report in app.reports() if report.id == report_id), None)
        file = app.index.pdf_path(report_id)
        if report is None or not file.is_file():
            raise HTTPException(404, "This report has been removed.")
        return FileResponse(file, media_type="application/pdf", content_disposition_type="inline", filename=f"{report.company} {report.year}.pdf",
                            headers={"X-Content-Type-Options": "nosniff", "Cross-Origin-Resource-Policy": "same-origin"})

    return gr.mount_gradio_app(server, build_page(app, copies_sent), path="/", max_file_size=LARGEST_PDF, show_error=False,
                               run_history=False,  # it would keep questions and answers in the browser, even about removed reports
                               app_kwargs={"docs_url": None, "redoc_url": None, "openapi_url": None}, **LOOKS)


def lock(folder: Path) -> IO:
    """Keep the folder to this program until the result is closed. A second copy could clear up a report that is being added."""
    file = open(folder / "app.lock", "w")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        raise ReportError(f"Report Assistant is already running. Open {ADDRESS}") from None
    return file


def check_port(port: int) -> None:
    with socket.socket() as trial:
        trial.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            trial.bind((HOST, port))
        except OSError as error:
            raise ReportError(f"Another program is using port {port}. Close it, then start Report Assistant again.") from error


def open_app(folder: Path, langfuse: Langfuse | None, embedder, reranker) -> ReportApp:
    uploads = folder / UPLOADS  # the page's own copies of added PDFs. Any that are left were never added
    shutil.rmtree(uploads, ignore_errors=True)
    uploads.mkdir(parents=True)
    os.environ["GRADIO_TEMP_DIR"] = str(uploads)
    return ReportApp(ReportIndex(folder, embedder, reranker), StoppableClient(QWEN), traces.Traces(folder / "traces", langfuse))


def main() -> None:
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.WARNING)
    folder = Path(os.environ.get("REPORT_ASSISTANT_DATA") or DATA).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        held = lock(folder)
        check_port(PORT)
        print("Opening your reports...", flush=True)
        try:
            langfuse = traces.connect()
        except ValueError as error:  # one of its two keys is missing
            print(f"Nothing will be sent to Langfuse: {error}")
            langfuse = None
        from rag.embedder import Embedder  # these take a few seconds to load
        from rag.reranker import Reranker
        app = open_app(folder, langfuse, Embedder(), Reranker())
    except ReportError as error:
        raise SystemExit(str(error)) from None
    with held:
        serve(build_server(app, langfuse is not None), PORT)


if __name__ == "__main__":
    main()
