import pytest
from pypdf import PageObject, PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject, NullObject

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


def test_one_enormous_word_is_split_without_losing_any_of_it():
    word = "".join(chr(97 + i % 26) for i in range(400))
    pieces = [p.text for p in split_pages([Page(1, None, word)], len, limit=50, overlap=0)]
    assert all(len(piece) <= 50 for piece in pieces) and "".join(pieces).replace(" ", "") == word


def test_no_more_than_the_overlap_is_repeated():
    text = " ".join(f"Sentence number {i}." for i in range(40))
    passages = split_pages([Page(1, None, text)], words, limit=30, overlap=10)
    for before, after in zip(passages, passages[1:]):
        repeated = [s for s in after.text.split(". ") if s.rstrip(".") in before.text]
        assert words(" ".join(repeated)) <= 10


def test_passages_end_where_sentences_end():
    text = " ".join(f"This is sentence number {i} of the page." for i in range(40))
    assert all(p.text.endswith("page.") for p in split_pages([Page(1, None, text)], words, limit=30, overlap=10))


def test_the_usual_limit_is_250():
    assert max(words(p.text) for p in split_pages([Page(1, None, "One two three four five. " * 200)], words)) == 250


def edited(pdf, change):
    """Rewrite a PDF after changing it with pypdf."""
    writer = PdfWriter(clone_from=pdf)
    change(writer)
    writer.write(pdf)
    return pdf


def break_page(writer, number):
    """Damage one page, as a faulty PDF maker might."""
    writer.pages[number - 1]["/Contents"].get_object()[NameObject("/Filter")] = NameObject("/NoSuchFilter")


def test_printed_page_numbers_are_read(tmp_path):
    pdf = edited(make_pdf(tmp_path / "a.pdf", [LONG_A, LONG_A, LONG_B]), lambda w: (
        w.set_page_label(0, 1, style="/r"), w.set_page_label(2, 2, style="/D")))
    assert [p.label for p in read_pages(pdf)] == ["i", "ii", "1"]


def test_printed_page_numbers_are_not_invented(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [LONG_A, LONG_B])
    assert "/PageLabels" not in PdfReader(pdf).trailer["/Root"]
    assert [p.label for p in read_pages(pdf)] == [None, None]


def test_broken_page_labels_do_not_refuse_a_report(tmp_path):
    pdf = edited(make_pdf(tmp_path / "a.pdf", [LONG_A]),
                 lambda w: w.root_object.update({NameObject("/PageLabels"): NameObject("/Nonsense")}))
    assert [p.label for p in read_pages(pdf)] == [None]


def test_one_damaged_page_is_skipped(tmp_path, caplog):
    pdf = edited(make_pdf(tmp_path / "a.pdf", [LONG_A, LONG_A, LONG_B]), lambda w: break_page(w, 2))
    pages = read_pages(pdf)
    assert [p.number for p in pages] == [1, 2, 3] and pages[1].text == "" and "Beta" in pages[2].text
    assert "page 2" in caplog.text


def test_mostly_damaged_report_is_refused(tmp_path):
    pdf = edited(make_pdf(tmp_path / "a.pdf", [LONG_A, LONG_A, LONG_B]), lambda w: (break_page(w, 1), break_page(w, 2)))
    with pytest.raises(ReportError, match="could not be read"):
        read_pages(pdf)


def test_report_with_no_pages_is_refused(tmp_path):
    PdfWriter().write(tmp_path / "a.pdf")
    with pytest.raises(ReportError, match="no pages"):
        read_pages(tmp_path / "a.pdf")


@pytest.mark.parametrize("texts, accepted", [
    (["x" * 110, ""], True),               # exactly half are pictures
    (["x" * 110, "x" * 80, "x" * 80], False),  # more than half
])
def test_how_many_picture_pages_are_too_many(tmp_path, texts, accepted):
    pdf = make_pdf(tmp_path / "a.pdf", texts)
    if accepted:
        assert len(read_pages(pdf)) == 2
    else:
        with pytest.raises(ReportError, match="pictures"):
            read_pages(pdf)


def test_characters_that_break_searching_are_replaced(tmp_path, monkeypatch):
    # Some fonts store "fi" as one character, and faulty ones give characters that can't be saved.
    monkeypatch.setattr(PageObject, "extract_text", lambda self: LONG_A + "pro\ufb01t e\ufb00ect o\ufb03ce 5\u00b2 \ud800 \x00.")
    text = read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A]))[0].text
    assert "profit effect office 5\u00b2" in text
    assert "\x00" not in text and text.encode("utf-8")


def test_missing_file_is_not_called_damaged(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_pages(tmp_path / "missing.pdf")


def test_hyphenated_words_split_across_lines_are_rejoined(tmp_path, monkeypatch):
    monkeypatch.setattr(PageObject, "extract_text", lambda self: LONG_A + "long-\nterm debt -\nnet")
    assert "long-term debt -\nnet" in read_pages(make_pdf(tmp_path / "a.pdf", [LONG_A]))[0].text


def test_very_long_lists_inside_a_pdf_are_accepted(tmp_path):
    # Microsoft's 2024 to 2026 reports hold lists of up to 135,154 items. pypdf stops at 100,000 unless told otherwise.
    pdf = edited(make_pdf(tmp_path / "a.pdf", [LONG_A]),
                 lambda w: w.root_object.update({NameObject("/Extra"): ArrayObject([NullObject()] * 136_000)}))
    assert "Alpha" in read_pages(pdf)[0].text
