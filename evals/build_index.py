"""Builds the index used for testing from the public reports. It is separate from the app's own reports,
so adding a report on the page can't change the scores.
"""
import hashlib
import inspect
import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path

from evals.reports import WORKSPACE, PublicReport, check_download, fingerprint, load_reports
from rag import embedder as embedder_module, ingest, keywords, models
from rag.embedder import MODEL, REVISION, Embedder
from rag.index import ReportIndex
from rag.ingest import LIMIT, OVERLAP, ReportError
from rag.reranker import Reranker
from rag.vectors import VectorStore


def settings() -> dict:
    """What the scores depend on. These are saved with every set of results."""
    return {"model": MODEL, "model_revision": REVISION, "passage_limit": LIMIT, "overlap": OVERLAP,
            "versions": versions()}


def versions() -> dict[str, str]:
    """The libraries that could change the text or the embeddings."""
    return {name: version(name) for name in ("pypdf", "tokenizers", "onnxruntime", "chromadb", "numpy")}


def _code() -> list[str]:
    """The code that reads and stores reports. Searching is left out, because it doesn't change what is stored."""
    return [*(fingerprint(Path(module.__file__)) for module in (ingest, embedder_module, models)), keywords.TABLES,
            *(inspect.getsource(part) for part in (ReportIndex.add, keywords.PassageStore.add,
                                                   VectorStore.__init__, VectorStore.add))]


def build(folder: Path = WORKSPACE, reports: list[PublicReport] | None = None,
          embedder=None, reranker=None) -> tuple[ReportIndex, dict[str, int]]:
    """Open the index, and the id each report has in it. Built first if anything it depends on has changed."""
    reports = load_reports() if reports is None else reports
    if embedder is None:
        embedder, reranker = Embedder(), Reranker()
    everything = json.dumps([settings(), _code(), [(r.id, r.company, r.year, r.sha256) for r in reports]])
    name = f"index-{hashlib.sha256(everything.encode()).hexdigest()[:12]}"
    for finished in folder.glob(f"{name}-*/ids.json"):  # written last, so a half-built index is never used
        return ReportIndex(finished.parent, embedder, reranker), json.loads(finished.read_text(encoding="utf-8"))

    problems = []
    for report in reports:
        try:
            check_download(report)
        except ReportError as e:
            problems.append(str(e))
    if problems:  # all of them together, so that they can be put right in one go
        raise ReportError("\n".join(problems))
    for old in folder.glob("index-*"):
        shutil.rmtree(old)
    # A new name each time, because ChromaDB can't reopen a folder that was deleted while the program was running
    current = folder / f"{name}-{time.time_ns()}"
    index, ids = ReportIndex(current, embedder, reranker), {}
    for report in reports:
        start = time.perf_counter()
        ids[report.id] = index.add(report.pdf, report.company, report.year).id
        print(f"Added {report.id} in {time.perf_counter() - start:.0f} seconds", flush=True)
    (current / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    return index, ids


if __name__ == "__main__":
    for report in build()[0].reports():
        print(f"{report.company} {report.year}: {report.pages} pages, {report.passages} passages")
