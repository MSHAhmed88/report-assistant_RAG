"""Builds the index used for testing from the public reports. It is separate from the app's own reports,
so adding a report on the page can't change the scores.
"""
import hashlib
import json
import shutil
import time
from pathlib import Path

from evals.reports import WORKSPACE, PublicReport, check_download, fingerprint, load_reports
from rag import embedder as embedder_module, ingest, keywords, vectors
from rag.embedder import MODEL, REVISION, Embedder
from rag.index import ReportIndex
from rag.ingest import LIMIT, OVERLAP


def settings() -> dict:
    """What the scores depend on. These are saved with every set of results."""
    return {"model": MODEL, "model_revision": REVISION, "passage_limit": LIMIT, "overlap": OVERLAP}


def build(folder: Path = WORKSPACE, reports: list[PublicReport] | None = None,
          embedder=None) -> tuple[ReportIndex, dict[str, int]]:
    """Open the index, and the id each report has in it. Built first if anything it depends on has changed."""
    reports = load_reports() if reports is None else reports
    embedder = embedder or Embedder()
    # The code is included too, because a change to how pages are read or stored would otherwise be missed.
    code = [fingerprint(Path(module.__file__)) for module in (ingest, embedder_module, keywords, vectors)]
    everything = json.dumps([settings(), code, [(r.id, r.company, r.year, r.sha256) for r in reports]])
    current = folder / f"index-{hashlib.sha256(everything.encode()).hexdigest()[:12]}"
    finished = current / "ids.json"  # written last, so a half-built index is never used
    if finished.exists():
        return ReportIndex(current, embedder), json.loads(finished.read_text(encoding="utf-8"))

    for report in reports:
        check_download(report)
    for old in folder.glob("index-*"):
        shutil.rmtree(old)
    index, ids = ReportIndex(current, embedder), {}
    for report in reports:
        start = time.perf_counter()
        ids[report.id] = index.add(report.pdf, report.company, report.year).id
        print(f"Added {report.id} in {time.perf_counter() - start:.0f} seconds", flush=True)
    finished.write_text(json.dumps(ids), encoding="utf-8")
    return index, ids


if __name__ == "__main__":
    for report in build()[0].reports():
        print(f"{report.company} {report.year}: {report.pages} pages, {report.passages} passages")
