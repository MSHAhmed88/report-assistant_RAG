import json

import pytest

from evals import build_index
from evals.build_index import build
from evals.questions import Expected, Question
from evals.reports import PublicReport
from evals.retrieval import find, is_found, run
from rag.index import Hit
from tests.fake_embedder import FakeEmbedder
from tests.pdfs import make_pdf

IDS = {"acme-2025": 1, "acme-2024": 2}
SINGLE = Question("one", "single", "test", "Did debt fall?", ("acme-2025",),
                  (Expected("acme-2025", (4, 9), "debt fell"),))
COMPARISON = Question("two", "comparison", "test", "How did debt change?", ("acme-2025", "acme-2024"),
                      (Expected("acme-2025", (4,), "debt fell"), Expected("acme-2024", (7, 8), "debt rose")))
NONE = Question("none", "unanswerable", "test", "Who is the caterer?", ("acme-2025",), ())


def hit(report_id, page, score=1.0):
    return Hit(page, report_id, page, None, "text", score)


class FakeIndex:
    """Acme 2025 always has the best matches."""

    def search_keywords(self, question, report_ids, limit):
        hits = [hit(report_id, page, 10 / report_id - page / 10) for report_id in report_ids for page in range(1, 6)]
        return sorted(hits, key=lambda h: -h.score)[:limit]


@pytest.mark.parametrize("question, hits, found", [
    (SINGLE, [hit(1, 1), hit(1, 4)], True),
    (SINGLE, [hit(1, 9)], True),              # a second page that also answers it
    (SINGLE, [hit(2, 4)], False),             # the right page number in the wrong report
    (SINGLE, [hit(1, 5)], False),
    (SINGLE, [], False),
    (COMPARISON, [hit(1, 4), hit(2, 8)], True),
    (COMPARISON, [hit(1, 4), hit(2, 1)], False),  # only one of the two reports
    (COMPARISON, [hit(1, 4), hit(1, 7)], False),
    (NONE, [hit(1, 1)], None),
])
def test_is_found(question, hits, found):
    assert is_found(question, hits, IDS) is found


def test_single_questions_get_three_passages_from_the_ticked_report():
    assert [h.report_id for h in find(FakeIndex(), SINGLE, IDS, "keyword")] == [1, 1, 1]
    assert len(find(FakeIndex(), NONE, IDS, "keyword")) == 3


def test_comparisons_get_two_passages_from_each_report():
    # The four best matches are all in Acme 2025.
    assert [h.report_id for h in find(FakeIndex(), COMPARISON, IDS, "keyword")] == [1, 1, 2, 2]


def test_every_report_can_be_searched_instead_of_the_ticked_ones():
    asked = Question("late", "single", "test", "Did debt fall?", ("acme-2024",), ())
    assert [h.report_id for h in find(FakeIndex(), asked, IDS, "keyword", all_reports=True)] == [1, 1, 1]
    assert [h.report_id for h in find(FakeIndex(), COMPARISON, IDS, "keyword", all_reports=True)] == [1, 1, 1, 1]


def test_run_saves_and_prints_the_scores(tmp_path, capsys):
    file = run(FakeIndex(), [SINGLE, COMPARISON, NONE], IDS, ["keyword"], tmp_path / "results")
    saved = json.loads(file.read_text(encoding="utf-8"))
    assert file.name.startswith("retrieval-") and saved["settings"]["passage_limit"] == 250
    assert [(a["id"], a["method"], a["found"]) for a in saved["answers"]] == [
        ("one", "keyword", False), ("two", "keyword", False), ("none", "keyword", None)]
    assert saved["answers"][0]["hits"][0] == {"report": "acme-2025", "page": 1, "score": 9.9}
    printed = capsys.readouterr().out
    assert "single (1)" in printed and "0/1" in printed
    assert "one: expected acme-2025 p4 or p9; found acme-2025 p1, acme-2025 p2, acme-2025 p3" in printed
    assert "none:" not in printed


def test_index_is_built_once_and_rebuilt_when_something_changes(tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path / "acme-2025.pdf", ["Net debt fell sharply after the sale of two factories. " * 3] * 2)
    report = PublicReport("acme-2025", "Acme", 2025, "https://example.com", build_index.fingerprint(pdf), tmp_path)
    embedder = FakeEmbedder()
    index, ids = build(tmp_path / "work", [report], embedder)
    assert index.reports()[0].company == "Acme" and ids == {"acme-2025": index.reports()[0].id}

    first = index.pdf_path(ids["acme-2025"]).stat().st_mtime_ns
    index, ids = build(tmp_path / "work", [report], embedder)
    assert index.pdf_path(ids["acme-2025"]).stat().st_mtime_ns == first

    monkeypatch.setattr(build_index, "LIMIT", 100)
    index, ids = build(tmp_path / "work", [report], embedder)
    assert index.pdf_path(ids["acme-2025"]).stat().st_mtime_ns > first and len(index.reports()) == 1


def test_a_half_built_index_is_built_again(tmp_path):
    pdf = make_pdf(tmp_path / "acme-2025.pdf", ["Net debt fell sharply after the sale of two factories. " * 3])
    good = PublicReport("acme-2025", "Acme", 2025, "https://example.com", build_index.fingerprint(pdf), tmp_path)
    missing = PublicReport("acme-2024", "Acme", 2024, "https://example.com", "0", tmp_path)
    with pytest.raises(Exception, match="Download"):
        build(tmp_path / "work", [good, missing], FakeEmbedder())
    index, ids = build(tmp_path / "work", [good], FakeEmbedder())
    assert len(index.reports()) == 1
