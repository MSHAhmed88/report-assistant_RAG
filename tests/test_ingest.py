import pytest

from rag.ingest import Page, ReportError, read_pages, split_pages
from tests.pdfs import make_pdf

LONG_A = "Alpha is the first page of this report. " * 5
LONG_B = "Beta is the second page of this report. " * 5


def words(text):
    """Stands in for the real token counter."""
    return len(text.split())


def test_pages_are_counted_from_one(tmp_path):
    pages = read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A, LONG_B]))
    assert [p.number for p in pages] == [1, 2]
    assert "Alpha" in pages[0].text and "Beta" in pages[1].text


def test_one_picture_page_does_not_shift_the_numbers(tmp_path):
    pages = read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A, "", LONG_B]))
    assert "Beta" in next(p.text for p in pages if p.number == 3)


def test_scanned_report_is_refused(tmp_path):
    with pytest.raises(ReportError, match="pictures"):
        read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A, "", "", ""]))


def test_password_protected_report_is_refused(tmp_path):
    with pytest.raises(ReportError, match="password"):
        read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A], password="x"))


def test_report_that_only_restricts_editing_can_be_read(tmp_path):
    # Companies often publish reports like this. They open without a password.
    assert "Alpha" in read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A], owner_password="x"))[0].text


@pytest.mark.parametrize("content", [b"not a pdf", b"", b"%PDF-1.7\nbroken"])
def test_file_that_is_not_a_pdf_is_refused(tmp_path, content):
    file = tmp_path / "a.pdf"
    file.write_bytes(content)
    with pytest.raises(ReportError, match="could not be read"):
        read_pages(file)


def test_passages_stay_within_the_limit_and_one_page():
    pages = [Page(1, "i", "One two three. " * 100), Page(2, "ii", "Four five six. " * 100)]
    passages = split_pages(pages, words, limit=50, overlap=10)
    assert all(words(p.text) <= 50 for p in passages)
    assert not any("One" in p.text and "Four" in p.text for p in passages)
    assert {(p.page, p.label) for p in passages} == {(1, "i"), (2, "ii")}


def test_neighbouring_passages_overlap():
    text = " ".join(f"Sentence number {i}." for i in range(40))
    first, second = split_pages([Page(1, None, text)], words, limit=30, overlap=10)[:2]
    assert first.text.split(". ")[-1].rstrip(".") in second.text


def test_no_words_are_lost():
    text = " ".join(f"Sentence number {i} ends{' here' * (i % 9)}." for i in range(60))
    passages = split_pages([Page(1, None, text)], words, limit=30, overlap=10)
    assert all(any(f"number {i} " in p.text for p in passages) for i in range(60))


def test_a_long_sentence_after_overlap_stays_within_the_limit():
    text = "Five words are in this. " * 6 + "word " * 28 + "end."
    assert all(words(p.text) <= 30 for p in split_pages([Page(1, None, text)], words, limit=30, overlap=10))


def test_one_very_long_sentence_is_still_split():
    passages = split_pages([Page(1, None, "word " * 500)], words, limit=50)
    assert all(words(p.text) <= 50 for p in passages) and sum(words(p.text) for p in passages) >= 500


def test_spaces_and_line_breaks_are_tidied():
    assert [p.text for p in split_pages([Page(1, None, "Net  debt\nfell   sharply.")], words)] == ["Net debt fell sharply."]


def test_blank_pages_give_no_passages():
    assert split_pages([Page(1, None, "  \n ")], words) == []


def test_one_enormous_word_is_split():
    assert all(len(p.text) <= 50 for p in split_pages([Page(1, None, "." * 400)], len, limit=50, overlap=10))
