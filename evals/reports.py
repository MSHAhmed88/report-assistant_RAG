"""The public reports used for testing, listed in reports.toml. The PDFs themselves are not on GitHub."""
import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from rag.ingest import ReportError

FOLDER = Path(__file__).resolve().parent
WORKSPACE = FOLDER / "workspace"


@dataclass(frozen=True)
class PublicReport:
    id: str
    company: str
    year: int
    url: str
    sha256: str  # a fingerprint of the file, so everyone tests with exactly the same report
    folder: Path = WORKSPACE / "documents"

    @property
    def pdf(self) -> Path:
        return self.folder / f"{self.id}.pdf"


def load_reports(file: Path = FOLDER / "reports.toml") -> list[PublicReport]:
    reports = [PublicReport(**entry) for entry in tomllib.loads(file.read_text(encoding="utf-8")).get("report", [])]
    ids = [report.id for report in reports]
    for name in ids:
        if ids.count(name) > 1:
            raise ReportError(f"{name} is listed twice in {file.name}.")
    return reports


def fingerprint(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_download(report: PublicReport) -> None:
    """Raise ReportError unless the right PDF is in place."""
    if not report.pdf.exists():
        raise ReportError(f"Download {report.url} and save it as {report.pdf}")
    if fingerprint(report.pdf) != report.sha256:
        raise ReportError(f"{report.pdf} is different from the report used in the tests. Download it again from {report.url}")
