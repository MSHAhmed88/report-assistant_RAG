"""Prints the text taken from some pages, to compare with the PDF by eye.

    python -m evals.show_pages nvidia-2026 15 40
"""
import sys

from evals.reports import check_download, load_reports
from rag.ingest import ReportError, read_pages


def main() -> None:
    known = {report.id: report for report in load_reports()}
    if len(sys.argv) < 3 or sys.argv[1] not in known or not all(n.isdigit() for n in sys.argv[2:]):
        sys.exit(f"Give a report and page numbers. Reports: {', '.join(known)}")
    report = known[sys.argv[1]]
    try:
        check_download(report)
        pages = read_pages(report.pdf)
    except ReportError as e:
        sys.exit(str(e))
    for number in map(int, sys.argv[2:]):
        text = pages[number - 1].text if 1 <= number <= len(pages) else f"(there are only {len(pages)} pages)"
        print(f"===== {report.id}, page {number} =====\n{text}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
