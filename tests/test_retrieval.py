import json
import shutil
import time

import pytest

from evals import build_index
from evals import retrieval
from evals.build_index import build
from evals.questions import Expected, Question
from evals.reports import PublicReport
from evals.retrieval import find, is_answered, is_found, run
from rag.index import Hit, ReportIndex
from rag.ingest import ReportError
from tests.fake_embedder import FakeEmbedder
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf

IDS = {"acme-2025": 1, "acme-2024": 2}
SINGLE = Question("one", "single", "test", "Did debt fall?", ("acme-2025",),
                  (Expected("acme-2025", (4, 9), "debt fell"),))
COMPARISON = Question("two", "comparison", "test", "How did debt change?", ("acme-2025", "acme-2024"),
                      (Expected("acme-2025", (4,), "debt fell"), Expected("acme-2024", (7, 8), "debt rose")))
NONE = Question("none", "unanswerable", "test", "Who is the caterer?", ("acme-2025",), ())


def hit(report_id, page, score=1.0, text="text"):
    return Hit(page, report_id, page, None, text, score)


class FakeIndex:
    """Acme 2025 always has the best matches."""

    def search(self, question, report_ids, limit, method):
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


def test_a_comparison_may_list_several_places_in_one_report():
    question = Question("two", "comparison", "test", "How did debt change?", ("acme-2025", "acme-2024"),
                        (*COMPARISON.expected, Expected("acme-2025", (30,), "borrowings fell")))
    assert is_found(question, [hit(1, 4), hit(2, 8)], IDS) and is_found(question, [hit(1, 30), hit(2, 8)], IDS)


@pytest.mark.parametrize("question, hits, answered", [
    (SINGLE, [hit(1, 4, text="In May debt  fell again.")], True),
    (SINGLE, [hit(1, 4, text="The right page, but a different paragraph.")], False),
    (SINGLE, [hit(1, 5, text="debt fell")], False),       # those words on a page that wasn't agreed
    (SINGLE, [hit(2, 4, text="debt fell")], False),
    (COMPARISON, [hit(1, 4, text="debt fell"), hit(2, 7, text="debt rose")], True),
    (COMPARISON, [hit(1, 4, text="debt fell"), hit(2, 7, text="something else")], False),
    (NONE, [hit(1, 1)], None),
])
def test_is_answered_needs_the_answer_itself_not_only_its_page(question, hits, answered):
    assert is_answered(question, hits, IDS) is answered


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
    assert saved["answers"][0]["hits"][0] == {"report": "acme-2025", "page": 1, "passage": 1, "score": 9.9}
    printed = capsys.readouterr().out
    assert "single (1)" in printed and "0/1" in printed
    assert "one: expected acme-2025 p4 or p9; found acme-2025 p1, acme-2025 p2, acme-2025 p3" in printed
    assert "none:" not in printed


def test_run_counts_pages_and_answers_separately(tmp_path, capsys):
    class RightPageWrongPassage:
        def search(self, question, report_ids, limit, method):
            return [hit(1, 4)]

    file = run(RightPageWrongPassage(), [SINGLE], IDS, ["keyword"], tmp_path)
    answer = json.loads(file.read_text(encoding="utf-8"))["answers"][0]
    assert answer["found"] is True and answer["answered"] is False
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("keyword"))
    assert row.split() == ["keyword", "1/1", "0/0", "0/1", "0/0", "0.000"]


def test_saved_run_says_what_produced_it(tmp_path, monkeypatch):
    def settings_of(**options):
        file = run(FakeIndex(), [SINGLE], IDS, ["keyword"], tmp_path, **options)
        return json.loads(file.read_text(encoding="utf-8"))["settings"]

    before = settings_of(split="practice", index_name="index-abc")
    assert (before["split"], before["index"], before["all_reports"]) == ("practice", "index-abc", False)
    assert before["questions"] and before["code"] and before["versions"]["pypdf"]
    assert before["reranker"] and before["reranker_revision"]
    monkeypatch.setattr(retrieval, "RAG", tmp_path / "changed")  # as if the search had been edited
    (tmp_path / "changed").mkdir()
    (tmp_path / "changed" / "index.py").write_text("different")
    assert settings_of(split="practice", index_name="index-abc")["code"] != before["code"]


@pytest.mark.parametrize("new, same", [
    ("LIMIT = 3  # was 2\nDEFAULT_METHOD = 'both'\n", True), ("LIMIT = 4\nDEFAULT_METHOD = 'keyword'\n", False)])
def test_only_code_that_could_change_a_result_changes_the_fingerprint(tmp_path, monkeypatch, new, same):
    """The default isn't used in a test run, and the scores are written in a comment beside it afterwards."""
    monkeypatch.setattr(retrieval, "RAG", tmp_path)
    (tmp_path / "index.py").write_text("LIMIT = 3\nDEFAULT_METHOD = 'keyword'\n")
    before = retrieval.describe(None)["code"]
    (tmp_path / "index.py").write_text(new)
    assert (retrieval.describe(None)["code"] == before) is same


@pytest.mark.parametrize("options, copied", [
    ([], [None]), (["--label", "New search"], ["New search"]), (["--split", "practice"], [])])
def test_only_runs_of_the_test_questions_are_copied(tmp_path, monkeypatch, options, copied):
    calls = []
    index = FakeIndex()
    index.folder = tmp_path
    monkeypatch.setattr(retrieval, "build", lambda: (index, IDS))
    monkeypatch.setattr(retrieval, "load_questions", lambda split: [SINGLE])
    monkeypatch.setattr(retrieval, "RESULTS", tmp_path)
    monkeypatch.setattr(retrieval, "copy_in_time", lambda file, label: calls.append((file.exists(), label)))
    monkeypatch.setattr("sys.argv", ["retrieval", *options])
    retrieval.main()
    assert calls == [(True, label) for label in copied]


def test_only_the_search_code_is_in_the_fingerprint(tmp_path, monkeypatch):
    """The code that writes answers can't change what is found, so it must not make old search results look outdated."""
    shutil.copytree(retrieval.RAG, tmp_path / "rag")
    monkeypatch.setattr(retrieval, "RAG", tmp_path / "rag")
    before = retrieval.describe(None)["code"]
    (tmp_path / "rag" / "answer.py").write_text("PROMPT = 'changed'")
    assert retrieval.describe(None)["code"] == before
    for name in ("embedder", "index", "ingest", "keywords", "models", "reranker", "vectors"):
        file = tmp_path / "rag" / f"{name}.py"
        original = file.read_text()
        file.write_text(original + "\nCHANGED = 1\n")
        assert retrieval.describe(None)["code"] != before, name
        file.write_text(original)


@pytest.mark.parametrize("setting", ["PASSAGES", "EACH_REPORT"])
def test_the_number_of_passages_is_part_of_the_settings(monkeypatch, setting):
    before = retrieval.describe(None)
    monkeypatch.setattr(retrieval, setting, 9)
    assert retrieval.describe(None) != before
    assert before["sqlite"] and before["python"]


def test_the_time_of_each_search_is_saved(tmp_path):
    class Slow(FakeIndex):
        def search(self, *args):
            time.sleep(0.02)
            return super().search(*args)
    answer = json.loads(run(Slow(), [SINGLE], IDS, ["keyword"], tmp_path).read_text())["answers"][0]
    assert 0.02 <= answer["seconds"] < 1


def test_two_runs_in_the_same_second_are_both_kept(tmp_path):
    files = {run(FakeIndex(), [SINGLE], IDS, ["keyword"], tmp_path) for _ in range(3)}
    assert len(files) == 3 and all(file.exists() for file in files)


def report_in(folder, name, text, company="Acme"):
    pdf = make_pdf(folder / f"{name}.pdf", [text * 3] * 2)
    return PublicReport(name, company, int(name[-4:]), "https://example.com", build_index.fingerprint(pdf), folder)


@pytest.fixture
def reports(tmp_path):
    return [report_in(tmp_path, "acme-2025", "Net debt fell sharply after the sale of two factories. "),
            report_in(tmp_path, "acme-2024", "Net debt rose sharply after the purchase of two factories. ")]


@pytest.mark.parametrize("options, methods, every", [
    ([], ["keyword", "meaning", "both", "reranked"], False), (["--method", "both", "--all-reports"], ["both"], True)])
def test_options_reach_the_run(tmp_path, monkeypatch, options, methods, every):
    index = FakeIndex()
    index.folder = tmp_path
    monkeypatch.setattr(retrieval, "build", lambda: (index, IDS))
    monkeypatch.setattr(retrieval, "load_questions", lambda split: [SINGLE])
    monkeypatch.setattr(retrieval, "RESULTS", tmp_path)
    monkeypatch.setattr("sys.argv", ["retrieval", "--split", "practice", *options])
    retrieval.main()
    saved = json.loads(next(tmp_path.glob("retrieval-*.json")).read_text())
    assert [a["method"] for a in saved["answers"]] == methods and saved["settings"]["all_reports"] is every


def test_a_missing_report_is_explained_without_a_traceback(monkeypatch):
    def missing():
        raise ReportError("Download this")
    monkeypatch.setattr(retrieval, "build", missing)
    monkeypatch.setattr("sys.argv", ["retrieval"])
    with pytest.raises(SystemExit, match="Download this"):
        retrieval.main()


def test_every_missing_download_is_named_at_once(tmp_path, reports):
    gone = [PublicReport(f"acme-{year}", "Acme", year, f"https://example.com/{year}", "0", tmp_path) for year in (2021, 2022)]
    with pytest.raises(ReportError, match="(?s)2021.*2022"):
        build(tmp_path / "work", [*reports, *gone], FakeEmbedder())


def test_index_is_built_once(tmp_path, reports):
    index, ids = build(tmp_path / "work", reports, FakeEmbedder())
    assert ids == {f"{r.company.lower()}-{r.year}": r.id for r in index.reports()} and len(ids) == 2
    embedder = FakeEmbedder()
    embedder.embed_passages = None  # nothing is embedded the second time
    reranker = FakeReranker()
    again, same_ids = build(tmp_path / "work", reports, embedder, reranker)
    assert again.folder == index.folder and same_ids == ids and again.reranker is reranker


@pytest.mark.parametrize("change", ["passage limit", "reading", "models", "adding", "storing words", "versions", "reports"])
def test_index_is_built_again_when_anything_it_depends_on_changes(tmp_path, reports, monkeypatch, change):
    old, _ = build(tmp_path / "work", reports, FakeEmbedder())
    if change == "passage limit":
        monkeypatch.setattr(build_index, "LIMIT", 100)
    elif change == "reading":
        (tmp_path / "ingest.py").write_text("changed")
        monkeypatch.setattr(build_index.ingest, "__file__", str(tmp_path / "ingest.py"))
    elif change == "models":
        (tmp_path / "models.py").write_text("changed")
        monkeypatch.setattr(build_index.models, "__file__", str(tmp_path / "models.py"))
    elif change == "adding":
        original = ReportIndex.add

        def add(self, pdf, company, year):
            return original(self, pdf, company, year)
        monkeypatch.setattr(ReportIndex, "add", add)
    elif change == "storing words":
        monkeypatch.setattr(build_index.keywords, "TABLES", build_index.keywords.TABLES.replace("porter ", ""))
    elif change == "versions":
        monkeypatch.setattr(build_index, "versions", lambda: {"pypdf": "99"})
    else:
        reports = reports[:1]
    new, ids = build(tmp_path / "work", reports, FakeEmbedder())
    assert new.folder != old.folder and len(new.reports()) == len(ids) == len(reports)
    assert not old.folder.exists()  # old indexes don't pile up


def test_a_half_built_index_is_never_used(tmp_path, reports):
    class StopsAtTheSecondReport(FakeEmbedder):
        calls = 0

        def embed_passages(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("stopped on purpose")
            return super().embed_passages(texts)

    with pytest.raises(RuntimeError):
        build(tmp_path / "work", reports, StopsAtTheSecondReport())
    index, ids = build(tmp_path / "work", reports, FakeEmbedder())
    assert len(index.reports()) == len(ids) == 2


def test_missing_download_is_named_before_anything_is_deleted(tmp_path, reports):
    old, _ = build(tmp_path / "work", reports, FakeEmbedder())
    missing = PublicReport("acme-2023", "Acme", 2023, "https://example.com/2023", "0", tmp_path)
    with pytest.raises(ReportError, match="https://example.com/2023"):
        build(tmp_path / "work", [*reports, missing], FakeEmbedder())
    assert old.folder.exists()
