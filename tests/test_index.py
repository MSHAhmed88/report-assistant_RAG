import sqlite3
import threading
import time
from contextlib import closing

import numpy as np
import pytest

from rag import keywords
from rag.index import DEFAULT_METHOD, RERANKED, Hit, ReportIndex, fuse, without_company
from rag.ingest import Passage, ReportError, read_pages
from tests.fake_embedder import FakeEmbedder
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf

# Every page needs about 100 characters, or the report is refused as pictures of text.
FILLER = " The directors reviewed this matter during the year and will report on it again in the next one."
ACME = ["Net debt fell sharply after the sale of two factories." + FILLER,
        "Our main risks are cyber attacks and the loss of key suppliers." + FILLER,
        "Total borrowings were lower at year end." + FILLER]
OTHER = ["Cyber risk is managed by a committee, and cyber insurance was renewed." + FILLER,
         "Sales grew in every region." + FILLER]


def fails(*args, **kwargs):
    raise RuntimeError("stopped on purpose")


@pytest.fixture
def index(tmp_path):
    return ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker())


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "acme.pdf", ACME)


@pytest.fixture
def acme(index, pdf):
    return index.add(pdf, "Acme", 2025)


@pytest.fixture
def other(index, tmp_path):
    return index.add(make_pdf(tmp_path / "other.pdf", OTHER), "Other", 2024)


def row_counts(index):
    with closing(sqlite3.connect(index.folder / "index" / "reports.db")) as db:
        return [db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in ("reports", "passages", "passage_words")]


def saved_pdfs(index):
    return sorted(file.name for file in (index.folder / "documents").iterdir())


def in_thread(job):
    """Start a job. Calling the result waits for the job and returns the error it raised, if any."""
    errors = []

    def run():
        try:
            job()
        except Exception as e:
            errors.append(e)

    thread = threading.Thread(target=run)
    thread.start()

    def finish():
        thread.join(20)
        return errors[0] if errors else None
    return finish


# ---------- adding ----------

def test_added_report_is_listed_and_its_pdf_is_kept(index, pdf, acme):
    assert (acme.company, acme.year, acme.pages, acme.passages) == ("Acme", 2025, 3, 3)
    assert index.reports() == [acme]
    assert index.pdf_path(acme.id).read_bytes() == pdf.read_bytes()
    assert index.vectors.report_ids() == {acme.id}


def test_same_pdf_cannot_be_added_twice(index, pdf, acme):
    with pytest.raises(ReportError, match="already.*Acme 2025"):
        index.add(pdf, "Acme", 2024)
    assert index.reports() == [acme]


def test_same_pdf_added_twice_at_once_is_still_refused(index, pdf, acme):
    index.passages.find_copy = lambda sha256: None  # both adds looked before either had saved
    with pytest.raises(ReportError, match="already"):
        index.add(pdf, "Acme", 2024)
    assert index.reports() == [acme] and index.vectors.report_ids() == {acme.id}
    assert saved_pdfs(index) == [f"{acme.id}.pdf"]


def test_unreadable_pdf_saves_nothing(index, tmp_path):
    locked = make_pdf(tmp_path / "locked.pdf", ACME, password="secret")
    with pytest.raises(ReportError, match="password"):
        index.add(locked, "Acme", 2025)
    assert index.reports() == [] and saved_pdfs(index) == []


def test_failed_add_saves_nothing(index, pdf):
    index.embedder.embed_passages = fails
    with pytest.raises(RuntimeError):
        index.add(pdf, "Acme", 2025)
    assert index.reports() == [] and saved_pdfs(index) == []


def test_failed_save_is_undone_in_both(index, pdf):
    # ChromaDB accepts the embeddings, then SQLite fails to commit
    index.passages.commit = fails
    with pytest.raises(RuntimeError):
        index.add(pdf, "Acme", 2025)
    assert index.reports() == [] and index.vectors.report_ids() == set()
    assert row_counts(index) == [0, 0, 0] and saved_pdfs(index) == []


def test_leftover_embeddings_are_never_given_to_the_next_report(index, pdf, tmp_path, monkeypatch):
    # An add fails and so does clearing up after it. SQLite then gives the next report the same ids.
    with monkeypatch.context() as broken:
        broken.setattr(index.passages, "commit", fails)
        broken.setattr(index.vectors, "remove", fails)
        with pytest.raises(RuntimeError):
            index.add(pdf, "Acme", 2025)
    other = index.add(make_pdf(tmp_path / "other.pdf", OTHER), "Other", 2024)
    assert index.vectors.counts() == {other.id: other.passages}
    best = index.vectors.closest(index.embedder.embed_question("sales"), [other.id], 1)[0]
    assert best[1] == pytest.approx(1, abs=1e-5)  # Other mentions sales; Acme doesn't


def test_clearing_up_a_failed_add_cannot_touch_another_report(index, pdf, tmp_path, monkeypatch):
    clearing, clear = threading.Event(), index._remove_files

    def slowly(report_id):
        clearing.set()
        time.sleep(0.5)  # time for the other add to save, if nothing makes it wait
        clear(report_id)

    def fails_once(connection):
        monkeypatch.undo()
        index._remove_files = slowly
        raise RuntimeError("stopped on purpose")

    monkeypatch.setattr(index.passages, "commit", fails_once)
    failing = in_thread(lambda: index.add(pdf, "Acme", 2025))
    clearing.wait(10)
    other = index.add(make_pdf(tmp_path / "other.pdf", OTHER), "Other", 2024)
    assert isinstance(failing(), RuntimeError)
    assert index.vectors.counts() == {other.id: other.passages} and index.pdf_path(other.id).exists()


def test_changes_wait_for_each_other(index, acme, other, tmp_path, monkeypatch):
    monkeypatch.setattr(keywords, "LOCK_WAIT", 0.1)  # so that SQLite gives up quickly if it is asked to wait
    saving, save = threading.Event(), index.vectors.add

    def slowly(*args):
        saving.set()
        time.sleep(0.5)
        save(*args)

    index.vectors.add = slowly
    new = make_pdf(tmp_path / "new.pdf", ["Revenue rose in all three divisions." + FILLER])
    adding = in_thread(lambda: index.add(new, "New", 2025))
    saving.wait(10)
    assert index.search_keywords("cyber", [acme.id], 1)  # searching doesn't have to wait
    index.remove(acme.id)
    assert adding() is None
    assert {r.company for r in index.reports()} == {"Other", "New"}
    assert index.vectors.report_ids() == {r.id for r in index.reports()}


def test_a_path_given_as_text_works(index, pdf, monkeypatch):
    monkeypatch.setattr("rag.index.read_pages", lambda file: read_pages(file) if file.name else None)
    assert index.add(str(pdf), "Acme", 2025).pages == 3


def test_more_passages_than_chromadb_takes_at_once(index, acme):
    index.vectors.batch = 2
    index.vectors.add(50, [501, 502, 503, 504, 505], np.eye(5, 384, dtype="float32"))
    assert index.vectors.report_ids() == {acme.id, 50}
    assert len(index.vectors.closest(np.eye(1, 384, dtype="float32")[0], [50], 10)) == 5


# ---------- removing ----------

def test_removing_leaves_nothing_behind(index, acme, other):
    pdf = index.pdf_path(acme.id)
    index.remove(acme.id)
    assert not pdf.exists() and [r.id for r in index.reports()] == [other.id]
    assert row_counts(index) == [1, other.passages, other.passages]
    assert index.vectors.report_ids() == {other.id}
    assert index.search_keywords("debt", [acme.id, other.id], 3) == []


def test_removed_ids_are_never_used_again(index, pdf, acme):
    old = index.search_keywords("cyber", [acme.id], 1)[0]
    index.remove(acme.id)
    again = index.add(pdf, "Acme", 2025)
    assert again.id > acme.id
    assert index.search_keywords("cyber", [again.id], 1)[0].passage_id > old.passage_id


def test_report_disappears_even_if_its_embeddings_cannot_be_removed(index, acme):
    pdf = index.pdf_path(acme.id)
    index.vectors.remove = fails
    with pytest.raises(RuntimeError):
        index.remove(acme.id)
    assert index.reports() == [] and not pdf.exists()


# ---------- restarting ----------

def test_index_survives_a_restart(index, acme):
    again = ReportIndex(index.folder, FakeEmbedder())
    assert again.reports() == [acme]
    assert again.search_keywords("cyber", [acme.id], 3)[0].page == 2
    assert again.vectors.report_ids() == {acme.id}


def test_leftovers_from_a_crash_are_cleared_at_the_next_start(index, acme):
    documents = index.folder / "documents"
    index.vectors.add(99, [9999], np.eye(1, 384, dtype="float32"))  # in ChromaDB only
    (documents / "99.pdf").write_bytes(b"leftover")
    (documents / "my notes.pdf").write_bytes(b"not made by this app")
    again = ReportIndex(index.folder, FakeEmbedder())
    assert again.vectors.report_ids() == {acme.id}
    assert saved_pdfs(again) == [f"{acme.id}.pdf", "my notes.pdf"]


def test_report_that_lost_its_embeddings_is_named_and_can_be_removed(index, acme, other):
    index.vectors.remove(acme.id)
    again = ReportIndex(index.folder, FakeEmbedder())
    with pytest.raises(ReportError, match="Acme 2025.*add it again"):
        again.search_keywords("cyber", [acme.id, other.id], 3)
    assert again.search_keywords("cyber", [other.id], 3)  # the others still work
    again.remove(acme.id)
    assert again.search_keywords("cyber", [acme.id, other.id], 3)


def test_report_that_lost_some_embeddings_or_its_pdf_is_named(index, acme, other):
    index.vectors._collection.delete(ids=[str(index.search_keywords("cyber", [acme.id], 1)[0].passage_id)])
    index.pdf_path(other.id).unlink()
    again = ReportIndex(index.folder, FakeEmbedder())
    for report, name in ((acme, "Acme 2025"), (other, "Other 2024")):
        with pytest.raises(ReportError, match=name):
            again.search_keywords("cyber", [report.id], 3)


# ---------- keyword search ----------

def test_keyword_search_finds_the_page(index, acme):
    hit = index.search_keywords("What about cyber?", [acme.id], 3)[0]
    assert (hit.report_id, hit.page) == (acme.id, 2) and "cyber attacks" in hit.text


def test_only_chosen_reports_are_searched(index, acme, other):
    assert {hit.report_id for hit in index.search_keywords("cyber risk", [acme.id], 5)} == {acme.id}
    assert index.search_keywords("cyber risk", [], 5) == []


def test_best_match_comes_first_and_the_limit_is_kept(index, acme, other):
    hits = index.search_keywords("cyber insurance directors", [acme.id, other.id], 4)
    assert len(hits) == 4 and hits[0].report_id == other.id and hits[0].page == 1
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_word_endings_match(index, acme):
    assert index.search_keywords("risk", [acme.id], 3)[0].page == 2  # the page says "risks"


@pytest.mark.parametrize("question", ['"cyber', "cyber AND (", "cyber*", "cyber - risk", "NEAR(cyber", "cyber's risk?",
                                      "text:cyber", "cyber\x00", "CYBER_"])
def test_punctuation_cannot_break_the_search(index, acme, question):
    assert index.search_keywords(question, [acme.id], 3)[0].page == 2


@pytest.mark.parametrize("question", ["", "What is it?", "???", "What's this?"])
def test_no_useful_words_finds_nothing(index, acme, question):
    assert index.search_keywords(question, [acme.id], 3) == []


def test_repeating_a_word_changes_nothing(index, acme):
    # Without this, a long pasted question that repeats a word could take many seconds.
    once = index.search_keywords("cyber risk", [acme.id], 3)
    assert index.search_keywords("cyber risk " * 50, [acme.id], 3) == once


# ---------- closest embeddings ----------

def test_closest_embeddings_come_from_the_chosen_reports(index, acme, other):
    question = index.embedder.embed_question("cyber")
    passage_id, similarity = index.vectors.closest(question, [acme.id], 2)[0]
    assert passage_id == index.search_keywords("cyber", [acme.id], 1)[0].passage_id
    assert similarity == pytest.approx(1, abs=1e-5)
    assert index.vectors.closest(question, [], 2) == []


def test_similarity_is_the_cosine(index):
    rows = np.zeros((2, 384), dtype="float32")
    rows[0, 0] = 1
    rows[1, :2] = 0.6, 0.8  # 0.6 of the way towards the question
    index.vectors.add(7, [70, 71], rows)
    assert index.vectors.closest(rows[0], [7], 2) == [(70, pytest.approx(1, abs=1e-5)), (71, pytest.approx(0.6, abs=1e-5))]


# ---------- meaning search ----------

def test_meaning_search_finds_different_words(index, acme):
    hits = index.search_meaning("How much is owed?", [acme.id], 2)
    assert [hit.page for hit in hits] == [1, 3] or [hit.page for hit in hits] == [3, 1]
    borrowings = next(hit for hit in hits if hit.page == 3)  # this page never says "owed" or "debt"
    assert "borrowings" in borrowings.text and borrowings.report_id == acme.id
    assert borrowings.score == pytest.approx(1, abs=1e-5)


def test_meaning_search_keeps_to_the_chosen_reports_in_order(index, acme, other):
    assert {hit.report_id for hit in index.search_meaning("hackers", [other.id], 5)} == {other.id}
    hits = index.search_meaning("hackers", [acme.id, other.id], 5)
    assert [hit.page for hit in hits[:2]] in ([2, 1], [1, 2]) and {hit.report_id for hit in hits[:2]} == {acme.id, other.id}
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert len(hits) == 5  # every passage there is, in both reports


def test_meaning_search_sees_reports_added_and_removed_later(index, acme, tmp_path):
    index.search_meaning("sales", [acme.id], 3)
    new = index.add(make_pdf(tmp_path / "new.pdf", ["Revenue rose in all three divisions." + FILLER]), "New", 2025)
    assert index.search_meaning("sales", [acme.id, new.id], 3)[0].report_id == new.id
    index.remove(new.id)
    assert {hit.report_id for hit in index.search_meaning("sales", [acme.id, new.id], 3)} == {acme.id}


def test_meaning_search_with_nothing_to_search(index, pdf):
    assert index.search_meaning("debt", [1], 3) == []  # nothing has been added
    report = index.add(pdf, "Acme", 2025)
    assert index.search_meaning("debt", [], 3) == []
    assert index.search_meaning("  ", [report.id], 3) == []
    assert len(index.search_meaning("debt", [report.id], 50)) == 3


def test_passages_only_in_chromadb_are_never_shown(index, acme):
    index.vectors.add(acme.id, [9999], index.embedder.embed_passages(["debt"]))
    assert 9999 not in [hit.passage_id for hit in index.search_meaning("debt", [acme.id], 10)]


def test_meaning_search_names_a_report_that_lost_its_embeddings(index, acme):
    index.vectors.remove(acme.id)
    with pytest.raises(ReportError, match="Acme 2025"):
        ReportIndex(index.folder, FakeEmbedder()).search_meaning("debt", [acme.id], 3)


def test_every_embedding_can_be_read_back(index, acme, other):
    ids, rows = index.vectors.all([other.id])
    assert len(ids) == other.passages and rows.shape == (other.passages, 384)
    best = ids[int(np.argmax(rows @ index.embedder.embed_question("sales")))]
    assert best == index.search_meaning("sales", [other.id], 1)[0].passage_id


def test_searching_while_a_report_is_being_removed_still_fills_the_list(index, acme, other):
    index.passages.remove(acme.id)  # SQLite has let it go, but ChromaDB hasn't yet
    hits = index.search_meaning("debt", [acme.id, other.id], 2)
    assert [hit.report_id for hit in hits] == [other.id] * 2


def test_report_removed_in_the_middle_of_a_search(index, acme, other):
    closest = index.vectors.closest

    def removed_meanwhile(*args):
        found = closest(*args)
        index.vectors.closest = closest
        index.remove(acme.id)
        return found

    index.vectors.closest = removed_meanwhile
    assert [hit.report_id for hit in index.search_meaning("debt", [acme.id, other.id], 2)] == [other.id] * 2


def test_searching_works_while_a_very_long_report_is_being_saved(index, acme, monkeypatch):
    monkeypatch.setattr(keywords, "LOCK_WAIT", 0.1)
    long = [Passage(page, None, f"{page} words about something else " * 40) for page in range(3000)]
    with index.passages.transaction() as connection:
        index.passages.add(connection, "Long", 2025, 3000, "abc", long)
        assert index.search_keywords("cyber", [acme.id], 1)[0].page == 2


# ---------- both searches together ----------

def hits(*passage_ids):
    return [Hit(passage_id, 1, 1, None, "text", 1 / place) for place, passage_id in enumerate(passage_ids, start=1)]


def test_second_in_both_lists_beats_first_in_only_one():
    fused = fuse([hits(1, 2, 3), hits(4, 2, 5)], 5)
    assert [hit.passage_id for hit in fused] == [2, 1, 4, 3, 5]  # 2 appears once
    assert fused[0].score == pytest.approx(2 / 62) and fused[1].score == pytest.approx(1 / 61)


def test_one_empty_list_changes_nothing():
    assert [hit.passage_id for hit in fuse([[], hits(3, 1, 2)], 3)] == [3, 1, 2]
    assert fuse([[], []], 3) == [] and len(fuse([hits(1, 2, 3)], 2)) == 2


def test_search_can_use_either_method_or_both(index, acme):
    keyword = index.search("cyber debt", [acme.id], 3, "keyword")
    meaning = index.search("cyber debt", [acme.id], 3, "meaning")
    assert keyword == index.search_keywords("cyber debt", [acme.id], 3)
    assert meaning == index.search_meaning("cyber debt", [acme.id], 3)
    assert index.search("cyber debt", [acme.id], 3, "both") == fuse([keyword, meaning], 3)
    assert index.search("cyber debt", [acme.id], 3) == index.search("cyber debt", [acme.id], 3, DEFAULT_METHOD)


def test_unknown_method_is_refused(index, acme):
    with pytest.raises(ValueError, match="guess"):
        index.search("debt", [acme.id], 3, "guess")


# ---------- re-ranking ----------

def test_reranking_puts_the_best_rated_passage_first(index, acme):
    assert index.search("cyber risks", [acme.id], 3, "both")[0].page == 2
    hits = index.search("cyber risks", [acme.id], 2, "reranked")
    assert hits[0].page == 1 and hits[0].score == 5 and len(hits) == 2  # page 1 mentions factories
    assert hits[0].score > hits[1].score


def test_reranker_reads_only_the_best_few_and_not_the_company_name(index, tmp_path):
    pages = [f"Debt note {n}." + FILLER for n in range(15)]
    acme = index.add(make_pdf(tmp_path / "long.pdf", pages), "Acme", 2025)
    index.search("What is Acme's debt?", [acme.id], 3, "reranked")
    assert index.reranker.asked == [("What is debt?", RERANKED)] and RERANKED == 10


def test_the_app_uses_the_reranker_unless_told_otherwise(index, acme):
    index.search("cyber risks", [acme.id], 3)
    assert len(index.reranker.asked) == 1


@pytest.mark.parametrize("silent", ["search_keywords", "search_meaning"])
def test_the_reranker_is_given_passages_from_both_searches(index, acme, monkeypatch, silent):
    monkeypatch.setattr(index, silent, lambda *_: [])
    assert index.search("cyber risks", [acme.id], 3, "reranked")


def test_nothing_found_means_nothing_to_rerank(index, acme):
    assert index.search("", [acme.id], 3, "reranked") == [] and index.search("debt", [], 3, "reranked") == []
    assert index.reranker.asked == []


def test_reranking_without_the_model_is_refused(index, acme):
    index.reranker = None
    with pytest.raises(ValueError, match="re-ranker"):
        index.search("debt", [acme.id], 3, "reranked")


# ---------- leaving out the company's name ----------

@pytest.mark.parametrize("question, companies, topic", [
    ("When do Nvidia's patents run out?", {"NVIDIA"}, "When do patents run out?"),
    ("When do NVIDIA’s patents run out?", {"Nvidia Corporation"}, "When do patents run out?"),
    ("What did Rolls-Royce Holdings plc sell?", {"Rolls-Royce Holdings plc"}, "What did sell?"),
    ("What did Rolls-Royce sell?", {"Rolls-Royce Holdings plc"}, "What did sell?"),
    ("Did Nvidia or Microsoft grow faster?", {"Nvidia", "Microsoft"}, "Did Nvidia or Microsoft grow faster?"),
    ("How many people pay for Microsoft 365?", {"Microsoft"}, "How many people pay for Microsoft 365?"),
    ("How do metadata rules affect Meta?", {"Meta"}, "How do metadata rules affect ?"),
    ("Who is Nvidia?", {"Nvidia"}, "Who is Nvidia?"),            # nothing useful would be left
    ("What is owed?", {"Company"}, "What is owed?"),
    ("What is owed?", {" "}, "What is owed?"),
    ("What is owed?", set(), "What is owed?"),
    ("Did Acme's 2025 revenue grow?", {"Acme Inc."}, "Did 2025 revenue grow?"),
    ("What does Acme-365 cost?", {"Acme"}, "What does Acme-365 cost?"),
    ("What does Acme Inc sell?", {"Acme Inc."}, "What does sell?"),
    ("What does Acme Inc. sell?", {"Acme Inc."}, "What does sell?"),
])
def test_company_name_is_left_out(question, companies, topic):
    assert without_company(question, companies) == topic


def test_both_searches_leave_out_the_name_when_one_company_is_chosen(index, tmp_path):
    pages = ["Acme was founded in Ohio. Acme makes anvils, and Acme sells Acme anvils worldwide." + FILLER,
             "Our patents expire between 2030 and 2041, and each one is reviewed every year." + FILLER]
    acme = index.add(make_pdf(tmp_path / "acme.pdf", pages), "Acme Inc.", 2025)
    asked = []
    embed = index.embedder.embed_question
    index.embedder.embed_question = lambda text: asked.append(text) or embed(text)
    assert index.search_keywords("When do Acme's patents expire?", [acme.id], 2)[0].page == 2
    assert [hit.page for hit in index.search_keywords("When do Acme's patents expire?", [acme.id], 2)] == [2]
    index.search_meaning("When do Acme's patents expire?", [acme.id], 1)
    assert asked == ["When do patents expire?"]

    other = index.add(make_pdf(tmp_path / "other.pdf", OTHER), "Other", 2024)
    index.search_meaning("Does Acme or Other owe more?", [acme.id, other.id], 1)
    assert asked[-1] == "Does Acme or Other owe more?"


def test_the_name_is_left_out_even_if_there_are_other_companies_reports(index, acme, other):
    assert index.topic("What is Acme's debt?", [acme.id]) == "What is debt?"
    assert index.topic("Is Acme's debt above Other's?", [acme.id, other.id]) == "Is Acme's debt above Other's?"


def test_chromadb_sends_no_usage_reports(index):
    assert index.vectors._client.get_settings().anonymized_telemetry is False
