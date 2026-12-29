import html
import re

import pytest

from rag import show
from rag.answer import NAME_A_TOPIC, REFUSAL, Answer, Checks, Source
from rag.app import View
from rag.keywords import Hit, Report
from rag.second_look import SecondLook

ACME, OLDER = Report(3, "Acme", 2025, 90, 300), Report(4, "Acme", 2024, 80, 200)


def source(number, text="Debt fell.", report=ACME, page=38, label=None, score=1.234):
    return Source(number, report, Hit(number, report.id, page, label, text, score))


def answered(text="Debt fell [1].", sources=None, searched=(ACME,), **changes):
    sources = [source(1)] if sources is None else sources
    given = {"question": "Did debt fall?", "report_ids": [ACME.id], "text": text, "reply": text, "sources": sources, "dropped": [],
             "found": [s.hit for s in sources], "checks": Checks([1], [], []), "refused_by": None, "unfinished": None,
             "seconds": {"search": 0.61, "first_word": 24.9, "total": 29.2, "second_look": None}, "stats": None, **changes}
    answer = Answer(**given)
    return View(list(searched), sources, answer.text, answer)


def plain(shown):
    """The words a reader sees."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", shown)).split())


NASTY = "<script>alert(1)</script><img src=x onerror=alert(1)> [x](javascript:alert(1)) **bold** ${alert(1)} {{value}}"


def test_text_from_a_report_is_never_run():
    acme = Report(3, NASTY, 2025, 90, 300)
    view = answered(NASTY + " [1].", [source(1, NASTY + " long" * 100, acme, label=NASTY)], (acme,), unfinished=NASTY,
                    checks=Checks([1], [], [NASTY]), second_look=SecondLook(NASTY, NASTY, 0.5, NASTY))
    for shown in (show.answer(view, NASTY), show.passages(view.sources), show.trace(view), show.notice(NASTY),
                 show.answer(View([acme], busy=True), NASTY)):
        assert "alert" in shown and "<script" not in shown and "<img" not in shown
        assert 'href="javascript' not in shown
        assert "${" not in shown and "{{" not in shown  # Gradio would read these as commands of its own


def test_a_citation_opens_its_page():
    view = answered("Debt fell [1], and sales rose [1, 2]. Costs [9].", [source(1), source(2, report=OLDER, page=7)])
    shown = show.answer(view, "Did debt fall?")
    link = '<a class="cite" href="/reports/3.pdf#page=38" target="_blank" rel="noopener" title="Acme 2025, page 38">1</a>'
    assert f'Debt fell <span class="cites">[{link}]</span>, and sales rose <span class="cites">[{link}, ' in shown
    assert 'href="/reports/4.pdf#page=7"' in shown and 'Costs <span class="cites">[9]</span>.' in shown


def test_the_brackets_of_a_citation_stay_on_one_line():
    assert '<span class="cites">[<a' in show.answer(answered(), "Q?") and "]</span>." in show.answer(answered(), "Q?")


def test_a_citation_with_a_zero_in_front_still_opens():
    assert ">1</a>]" in show.answer(answered("Debt fell [01].", [source(1)]), "Q?")


def test_a_citation_works_while_the_answer_is_being_written():
    assert 'href="/reports/3.pdf#page=38"' in show.answer(View([ACME], [source(1)], "Debt fell [1]", busy=True), "Did debt fall?")


@pytest.mark.parametrize("label, name", [("36", "page 38 (printed 36)"), ("38", "page 38"), (None, "page 38"), ("", "page 38")])
def test_the_printed_page_number_is_shown_when_it_differs(label, name):
    assert f"Acme 2025, {name}" in plain(show.passages([source(1, label=label)])).replace(" )", ")")
    assert "printed" in name or "printed" not in show.passages([source(1, label=label)])


def test_stopping_does_not_look_like_a_problem():
    assert "alert" not in show.notice("Stopped.") and "alert" in show.notice("Tick a report first.") and show.notice("") == ""


def test_a_long_passage_starts_shortened_and_can_be_opened():
    long = "Debt fell. " + "word " * 200 + "the very end."
    shown = show.passages([source(1), source(2, long)])
    assert shown.count("<details") == 1 and "the very end." in shown and "Show all" in shown


def test_waiting_says_how_long_it_usually_takes():
    assert "Searching Acme 2025" in plain(show.answer(View([ACME], busy=True), "Q?"))
    one = plain(show.answer(View([ACME], [source(1), source(2), source(3)], busy=True), "Q?"))
    assert "Qwen is reading 3 passages" in one and "20 to 35 seconds" in one
    two = plain(show.answer(View([OLDER, ACME], [source(1), source(2)], busy=True), "Q?"))
    assert "30 to 45 seconds" in two


def test_waiting_after_a_stop_may_take_longer():
    longer = "It may first finish reading the question you stopped, which can add 25 seconds."
    assert longer in plain(show.answer(View([ACME], [source(1)], busy=True, after_stop=True), "Q?"))
    assert longer not in plain(show.answer(View([ACME], [source(1)], busy=True), "Q?"))


def test_the_answer_names_what_was_asked_and_searched():
    words = plain(show.answer(answered(searched=(OLDER, ACME)), "Did debt fall?"))
    assert words.startswith("Did debt fall? Searched Acme 2024 and Acme 2025")
    assert "Evidence" in words and "Acme 2025, page 38" in words


@pytest.mark.parametrize("changes, warning", [
    ({"unfinished": "You stopped this answer."}, "You stopped this answer."),
    ({"checks": Checks([1], [], ["9%", "12"])}, "Check these figures. They aren't in the passages in this form: 9%, 12"),
    ({"dropped": [source(3)]}, "There was no room for passage 3, so Qwen didn't read it."),
    ({"checks": Checks([], [], [])}, "This answer names no passage, so check it against the ones below.")])
def test_the_answer_warns_about(changes, warning):
    assert warning in plain(show.answer(answered(**changes), "Q?")) and warning not in plain(show.answer(answered(), "Q?"))


BOTH = {"sources": [source(1), source(2, report=OLDER)], "searched": (OLDER, ACME)}


def test_a_comparison_that_uses_one_report_says_so():
    assert "This answer only cites Acme 2025. The passages from Acme 2024 are below." in plain(show.answer(answered(**BOTH), "Q?"))


@pytest.mark.parametrize("changes", [
    {**BOTH, "checks": Checks([1, 2], [], [])},
    {},  # only one report was asked about
    {**BOTH, "checks": Checks([], [], [])},  # this has a warning of its own
    {**BOTH, "refused_by": "qwen"},
    {**BOTH, "unfinished": "It was stopped."},  # it might have come to the other report
])
def test_other_answers_do_not_say_so(changes):
    assert "only cites" not in show.answer(answered(**changes), "Q?")


@pytest.mark.parametrize("refused_by, text, why", [
    ("search", REFUSAL, "No passage seemed related to the question, so Qwen wasn't asked."),
    ("topic", NAME_A_TOPIC, "The question named no topic to compare, so nothing was searched."),
    ("qwen", REFUSAL, "Qwen read the passages and found no answer in them.")])
def test_the_trace_says_who_refused(refused_by, text, why):
    view = answered(text, refused_by=refused_by, checks=Checks([], [], []))
    assert why in plain(show.trace(view)) and "names no passage" not in show.answer(view, "Q?") and "Evidence" not in show.answer(view, "Q?")
    may_be_wrong = "It sometimes misses one, so look at the passages below." in plain(show.answer(view, "Q?"))
    assert may_be_wrong == (refused_by == "qwen")


def test_the_trace_lists_scores_and_what_was_used():
    used, dropped, other = source(1), source(2, page=40, score=-3.21), source(3, page=50, score=-9.5)
    view = answered(sources=[used], dropped=[dropped], found=[used.hit, dropped.hit, other.hit],
                    seconds={"search": 0.61, "first_word": 24.9, "total": 29.2, "second_look": 2.06})
    rows = [plain(row) for row in re.findall(r"<tr>.*?</tr>", show.trace(view), re.DOTALL)][1:]
    assert rows == ["Acme 2025, page 38 1.23 Passage 1", "Acme 2025, page 40 -3.21 No room", "Acme 2025, page 50 -9.50 No"]
    words = plain(show.trace(view))
    assert all(step in words for step in ("Search 0.6 s", "First word 24.9 s", "Second look 2.1 s", "Total 29.2 s"))


@pytest.mark.parametrize("look, refused_by, said", [
    (SecondLook("Debt fell.", "Debt fell.", 0.45), None, "rated it 45% likely to answer the question. It needed 32%, so it was shown."),
    (SecondLook("Debt fell.", "Debt fell.", 0.1), "qwen", "rated it 10% likely to answer the question. It needed 32%, so the refusal stood."),
    (SecondLook("Something else."), "qwen", "That isn't a sentence in the passages, so the refusal stood."),
    (SecondLook("Debt", problem="You stopped this answer."), "qwen", "It ended early: You stopped this answer.")])
def test_the_trace_explains_the_second_look(look, refused_by, said):
    assert said in plain(show.trace(answered(second_look=look, refused_by=refused_by)))
