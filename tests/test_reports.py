import hashlib

import pytest

from evals.reports import PublicReport, check_download, load_reports
from rag.ingest import ReportError

ONE = """
[[report]]
id = "acme-2025"
company = "Acme"
year = 2025
url = "https://example.com/acme.pdf"
sha256 = "{}"
"""


@pytest.fixture
def listed(tmp_path):
    def write(text):
        file = tmp_path / "reports.toml"
        file.write_text(text, encoding="utf-8")
        return file
    return write


@pytest.fixture
def acme(tmp_path):
    sha = hashlib.sha256(b"the report").hexdigest()
    return PublicReport("acme-2025", "Acme", 2025, "https://example.com/acme.pdf", sha, tmp_path)


def test_reports_are_loaded(listed):
    report, = load_reports(listed(ONE.format("abc")))
    assert (report.id, report.company, report.year, report.sha256) == ("acme-2025", "Acme", 2025, "abc")
    assert report.pdf.parts[-4:] == ("evals", "workspace", "documents", "acme-2025.pdf")


def test_same_id_twice_is_refused(listed):
    with pytest.raises(ReportError, match="twice"):
        load_reports(listed(ONE + ONE))


def test_missing_download_says_where_to_get_it(acme):
    with pytest.raises(ReportError, match="https://example.com/acme.pdf"):
        check_download(acme)


def test_changed_file_is_refused(acme):
    acme.pdf.write_bytes(b"another report")
    with pytest.raises(ReportError, match="different"):
        check_download(acme)


def test_right_file_is_accepted(acme):
    acme.pdf.write_bytes(b"the report")
    check_download(acme)


def test_the_real_list_is_valid():
    reports = load_reports()
    assert all(len(r.sha256) == 64 and r.url.startswith("https://") for r in reports)
    years = [r.company for r in reports]
    assert any(years.count(company) >= 2 for company in years)
