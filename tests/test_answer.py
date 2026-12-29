import re

import pytest

from evals.questions import Question
from evals.retrieval import find as find_for_evaluation
from rag import answer as answer_module
from rag.answer import (CONTEXT, REFUSAL, REPLY, Answer, Assistant, Source, build_messages, check, find, fit, is_refusal,
                        names_no_topic, _says_more)
from rag.index import ReportIndex
from rag.ingest import ReportError
from rag.keywords import Hit, Report
from rag.second_look import sentence_in
from shared.llm_client import LLMClient, LLMError
from tests.fake_embedder import FakeEmbedder
from tests.fake_qwen import FakeQwen
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf

FILLER = " The directors reviewed this matter during the year and will report on it again in the next one."
PAGES = [f"Net debt note {n}, about cyber risk and the sale of two factories." + FILLER for n in range(1, 6)]
ACME, OTHER = Report(1, "Acme", 2025, 90, 300), Report(2, "Other", 2024, 80, 200)


@pytest.fixture
def index(tmp_path):
    return ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker())


@pytest.fixture
def acme(index, tmp_path):
    return index.add(make_pdf(tmp_path / "acme.pdf", PAGES), "Acme", 2025)


@pytest.fixture
def other(index, tmp_path):
    return index.add(make_pdf(tmp_path / "other.pdf", [page.replace("two", "ten") for page in PAGES]), "Other", 2024)


def source(number, text="Debt fell.", report=ACME, page=7, score=1.0):
    return Source(number, report, Hit(number, report.id, page, None, text, score))


# ---------- choosing passages ----------

def test_one_report_gives_three_passages(index, acme, other):
    use, found = find(index, "Is the cyber risk high?", [acme.id])
    assert len(use) == 3 and use == found[:3] and len(found) == 5
    assert {hit.report_id for hit in found} == {acme.id}


def test_two_reports_give_two_passages_each_in_the_order_ticked(index, acme, other):
    use, found = find(index, "Is the cyber risk high?", [other.id, acme.id])
    assert [hit.report_id for hit in use] == [other.id, other.id, acme.id, acme.id] and len(found) == 10


def test_three_or_more_reports_give_the_best_three(index, acme, other, tmp_path):
    third = index.add(make_pdf(tmp_path / "third.pdf", ["Sales grew." + FILLER]), "Third", 2023)
    use, found = find(index, "Is the cyber risk high?", [acme.id, other.id, third.id])
    assert len(use) == 3 and use == found[:3]


@pytest.mark.parametrize("kind, reports", [("single", ("acme",)), ("comparison", ("other", "acme"))])
def test_the_app_and_the_evaluation_use_the_same_passages(index, acme, other, kind, reports):
    ids = {"acme": acme.id, "other": other.id}
    question = Question("q", kind, "test", "Is the cyber risk high?", reports, ())
    assert find(index, question.question, [ids[r] for r in reports])[0] == find_for_evaluation(index, question, ids, "reranked")


# ---------- the prompt ----------

def test_each_passage_is_numbered_and_names_its_report_and_page():
    _, user = build_messages("Did debt fall?", [source(1), source(2, "Sales rose.", OTHER, 12)])
    assert "[1] Acme 2025, page 7:\nDebt fell." in user["content"]
    assert "[2] Other 2024, page 12:\nSales rose." in user["content"]


def test_the_question_comes_before_and_after_the_passages():
    _, user = build_messages("Did debt fall?", [source(1)])
    before, after = user["content"].split("Debt fell.")
    assert "Did debt fall?" in before and after.endswith("Did debt fall?")


def test_square_brackets_in_a_report_cannot_look_like_citations():
    _, user = build_messages("Why?", [source(1, "Debt fell [2], as in notes [3, 4].")])
    assert re.findall(r"\[[\d, ]+\]", user["content"]) == ["[1]"] and "(2)" in user["content"]


def test_only_a_comparison_gets_the_comparison_instructions():
    alone, _ = build_messages("Why?", [source(1), source(2)])
    both, _ = build_messages("Why?", [source(1), source(2, report=OTHER)])
    assert REFUSAL in alone["content"] and both["content"].startswith(alone["content"])
    assert "only one" in both["content"] and "only one" not in alone["content"]


def counter(*sizes):
    sizes = iter(sizes)
    return lambda messages: next(sizes)


def test_the_lowest_rated_passage_is_dropped_until_it_fits():
    sources = [source(1, score=3), source(2, score=1), source(3, score=2)]
    kept, messages = fit("Why?", sources, counter(1700, 1500))
    assert [s.number for s in kept] == [1, 3]  # the numbers stay, because the page has already shown them
    assert "[3] Acme" in messages[1]["content"] and "[2] Acme" not in messages[1]["content"]


def test_the_reply_has_room():
    assert CONTEXT - REPLY == 1648
    assert len(fit("Why?", [source(1), source(2)], counter(1648))[0]) == 2
    assert len(fit("Why?", [source(1), source(2)], counter(1649, 900))[0]) == 1


def test_a_comparison_keeps_a_passage_from_each_report():
    sources = [source(1, score=9), source(2, score=8), source(3, score=1, report=OTHER)]
    assert [s.number for s in fit("Why?", sources, counter(1700, 1500))[0]] == [1, 3]


def test_a_question_that_cannot_fit_is_refused():
    with pytest.raises(ReportError, match="shorter"):
        fit("Why?", [source(1), source(2, report=OTHER)], counter(1700, 1700, 1700))


# ---------- checking the reply ----------

@pytest.mark.parametrize("text, refusal", [
    ("The reports don't say.", True), ("The reports do not say.", True), ("The report doesn’t say", True),
    ("**The reports don't say.**", True), ("The reports don't say. [1]", True),
    ("The reports do not say how much electricity was used.", True),
    ("The reports don't say why, but sales fell 3% [1].", False), ("The reports don't say why, but sales fell.", False),
    ("The reports say that sales fell [1].", False), ("Sales fell [1]. The reports don't say why.", False), ("", False),
    # refusals in other words
    ("The report does not mention the length of the warranty.", True), ("The reports do not specify this.", True),
    ("The provided passages do not contain this information.", True), ("The Acme 2025 report does not say.", True),
    ("\"The reports don't say.\"", True), ("- The reports don't say.", True),
    ("The reports don't say. The passages only describe warranty costs [1].", True),
    ("The reports do not say how many were sold in 2025.", True),
    # answers that begin like a refusal
    ("The report does not say the exact length, only that warranties run for 1 to 3 years [1].", False),
    ("The reports don't say whether it changed, while the 2025 report gives 42,000 employees [1].", False),
    ("The reports do not say, yet sales rose [1].", False), ("The reports don't say why\nHowever, sales rose [1].", False),
    ("The reports don't say. Sales rose 12% [1].", False), ("The report does not say why, only that sales rose [1].", False)])
def test_refusals_are_recognised(text, refusal):
    assert is_refusal(text) is refusal


@pytest.mark.parametrize("text, refusal", [
    ("The passages do not contain the number of customers who cancelled Microsoft 365. [2]", True),
    ("The reports do not say whether sales fell 40%.", False), ("The reports do not say who cancelled Microsoft 365. Sales fell 3%.", False)])
def test_a_figure_from_the_question_does_not_make_a_refusal_an_answer(text, refusal):
    assert is_refusal(text, "How many customers cancelled Microsoft 365?") is refusal


@pytest.mark.parametrize("text, cited, not_given", [
    ("Debt fell [1].", [1], []), ("It fell [2], [1].", [1, 2], []), ("It fell [1, 2].", [1, 2], []), ("It fell [1][1].", [1], []),
    ("It fell [7].", [], [7]), ("It fell [1, 7].", [1], [7]), ("It fell.", [], []), ("It fell [sic].", [], []),
    ("It fell [1-3].", [1, 2, 3], []), ("It fell [2–4].", [2, 3], [4]), ("It fell [1 and 7].", [1], [7]),
    ("It fell [1, 2, and 7].", [1, 2], [7]), ("It fell [1; 7].", [1], [7]), ("It fell [Passage 7].", [], [7]),
    ("It fell 【7】.", [], [7]), ("It fell [1, page 7].", [1], []), ("It fell [1", [1], []), ("In [2025] it fell.", [], [])])
def test_citations_are_checked(text, cited, not_given):
    checks = check(text, [source(1), source(2), source(3)])
    assert (checks.cited, checks.not_given, checks.figures_not_found) == (cited, not_given, [])


MONEY = source(1, "Sales were $1,400 million, up 12.0% from 1,250. In Q4 they fell.")


@pytest.mark.parametrize("text, missing", [
    ("Sales were $1,400 million [1].", []), ("Sales were 1400 [1].", []), ("They grew 12% [1].", []),
    ("They grew 13% [1].", ["13%"]), ("They grew 150 [1].", ["150"]),
    ("In 2025 sales grew [1].", []),              # the report's year
    ("In Q3 the 10-K and 10-Q say so in Item 1A [1].", []),  # names, not figures
    ("1. Sales were 1,400 [1].\n2. They grew 12% [1].", []),  # a numbered list
    ("Sales were 1,400, then 1,500.", ["1,500"])])
def test_figures_that_are_not_in_the_passages_are_reported(text, missing):
    assert check(text, [MONEY]).figures_not_found == missing


def test_a_figure_that_only_the_question_mentions_is_reported(index, acme):
    """Agreeing with a mistaken question is a likely fault in a small model."""
    given, _ = ask(index, "Did the cyber risk fall 40%?", [acme], words=("Yes, it fell 40% [1].",))
    assert given[-1].checks.figures_not_found == ["40%"]


@pytest.mark.parametrize("question, broad", [
    ("What changed in the risks?", True), ("What is different this year?", True), ("How do Acme and Other compare?", True),
    ("What has changed at Acme since 2023?", True), ("How have the risk factors changed?", True),
    ("What are the major changes?", True),
    ("How did the cyber risk change?", False), ("Did staff numbers change?", False)])
def test_a_comparison_needs_a_topic(question, broad):
    assert names_no_topic(question, ["Acme", "Other"]) is broad


# ---------- the whole answer ----------

def ask(index, question, reports, **qwen):
    """Everything the page would receive, and what Qwen was sent."""
    with FakeQwen(**qwen) as fake:
        given = list(Assistant(index, LLMClient(fake.url)).ask(question, [r.id for r in reports]))
        return given, fake.requests


def test_sources_come_first_then_the_text_then_the_answer(index, acme):
    given, [sent] = ask(index, "Is the cyber risk high?", [acme], words=("Yes", " it", " is [1]."))
    assert [type(part) for part in given] == [list, str, str, str, Answer]
    sources, answer = given[0], given[-1]
    assert [s.number for s in sources] == [1, 2, 3] and sources[0].name.startswith("Acme 2025, page ")
    assert answer.text == "Yes it is [1]." and answer.checks.cited == [1]
    assert (answer.refused_by, answer.unfinished, answer.report_ids) == (None, None, [acme.id])
    assert answer.sources == sources and len(answer.found) == 5
    assert 0 <= answer.seconds["search"] <= answer.seconds["first_word"] <= answer.seconds["total"]
    assert answer.stats.tokens == 3
    assert sent["temperature"] == 0 and sent["max_tokens"] == REPLY


def test_a_refusal_is_shown_in_the_agreed_words(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=("The reports", " do not say."))
    assert given[-1].text == REFUSAL and given[-1].refused_by == "qwen"
    assert given[-1].reply == "The reports do not say."  # what Qwen really wrote, to find mistakes made here


@pytest.mark.parametrize("reply", ["[1]", "[7]", "**[1], [2]**", "..."])
def test_a_reply_without_a_word_is_a_refusal(index, acme, reply):
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=(reply,))
    assert [type(part) for part in given] == [list, Answer]
    assert (given[-1].text, given[-1].refused_by, given[-1].reply) == (REFUSAL, "qwen", reply)


@pytest.mark.parametrize("words, shown", [
    (("The", " reports", " do", " not", " say."), []),  # it may yet be replaced by the second look
    (("The", " reports", " do", " not", " say why,", " but", " sales fell."), ["The reports do not say why, but", " sales fell."]),
    (("The", " net", " debt fell."), ["The net debt fell."]),
    (("[1]", " Debt", " fell."), ["[1] Debt", " fell."]), (("Debt", " fell."), ["Debt", " fell."])])
def test_words_that_may_become_a_refusal_are_held_back(index, acme, words, shown):
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=words)
    assert given[1:-1] == shown and given[-1].seconds["first_word"] <= given[-1].seconds["total"]


@pytest.mark.parametrize("reply", [
    "The passages do not contain the number who cancelled Microsoft 365. [1]", "The reports do not say how many were sold in 2025.",
    "The report does not say when the 10-K was filed.", "[Passage 1] The reports do not say."])
def test_a_refusal_is_held_back_although_figures_arrive_one_digit_at_a_time(index, acme, reply):
    given, _ = ask(index, "Is the cyber risk of Microsoft 365 high?", [acme], words=tuple(re.findall(r"\d|\D+", reply)))
    assert [type(part) for part in given] == [list, Answer] and given[-1].refused_by == "qwen"


def test_a_figure_that_makes_a_reply_an_answer_is_shown_at_once(index, acme):
    words = ("The reports do not say why the sales of Acme fell ", "4", "0", "%", " in all.")
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=words)
    assert given[1:-1] == ["The reports do not say why the sales of Acme fell 40%", " in all."]


def test_a_long_answer_is_not_held_back_to_the_end(index, acme):
    words = tuple(f"{word} " for word in "The debt of the group and of all its many factories fell sharply this year [1].".split())
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=words)
    assert len(given) > 4 and "".join(given[1:-1]) == "".join(words)


def test_words_held_back_are_shown_if_the_reply_breaks_off(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], mode="drop", words=("The reports",))
    assert given[1:-1] == ["The reports"] and given[-1].unfinished


# ---------- the second look ----------

COPY = "Net debt note 1, about cyber risk and the sale of two factories."


def test_a_refusal_gets_a_second_look_and_shows_the_sentence_itself(index, acme):
    given, sent = ask(index, "Is the cyber risk high?", [acme], words=(REFUSAL,), later=(f'"{COPY.upper()}" [2]',), yes=0.9)
    answer = given[-1]
    number = next(s.number for s in answer.sources if "note 1," in s.hit.text)
    assert answer.text == f'The Acme 2025 report says: "{COPY}" [{number}]'
    assert [type(part) for part in given] == [list, Answer]  # the refusal was never shown
    assert (answer.refused_by, answer.reply, answer.checks.cited) == (None, REFUSAL, [number])
    assert answer.second_look.judged == COPY and answer.second_look.copied == f'"{COPY.upper()}" [2]' and answer.second_look.chance == pytest.approx(0.9)
    assert answer.checks.figures_not_found == [] and answer.seconds["first_word"] == pytest.approx(answer.seconds["total"], abs=0.1)
    assert 0 < answer.seconds["second_look"] <= answer.seconds["total"]
    assert sent[1]["messages"][:2] == sent[0]["messages"] and COPY in sent[2]["messages"][0]["content"]


@pytest.mark.parametrize("qwen", [
    {"later": (COPY,), "yes": 0.1},  # it doesn't answer the question
    {"later": ("Net debt fell by half during the year.",), "yes": 1.0},  # it is in no passage
    {"later": (" ",), "yes": 1.0}, {"later": (), "yes": 1.0}, {"later": ("Net debt",), "yes": 1.0}])
def test_a_refusal_stands_unless_a_real_sentence_answers_the_question(index, acme, qwen):
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=(REFUSAL,), **qwen)
    assert (given[-1].text, given[-1].refused_by) == (REFUSAL, "qwen") and given[-1].second_look


@pytest.mark.parametrize("reply", [
    "The reports do not say so directly. The warranty lasts 3 years [1].", "The reports don't say so directly. Acme and Other build them.",
    "The reports don't say. The passages only describe costs [1]."])
def test_a_refusal_that_says_anything_else_is_never_replaced(index, acme, reply):
    given, sent = ask(index, "Is the cyber risk 3 times as high?", [acme], words=(reply,), later=(COPY,), yes=1.0)
    assert given[-1].text == reply and given[-1].second_look is None and len(sent) == 1


def test_an_answer_gets_no_second_look(index, acme):
    given, sent = ask(index, "Is the cyber risk high?", [acme], words=("Yes [1].",), yes=1.0)
    assert given[-1].second_look is None and given[-1].seconds["second_look"] is None and len(sent) == 1


def test_a_comparison_needs_a_sentence_from_each_report(index, acme, other):
    theirs = COPY.replace("two", "ten")
    given, sent = ask(index, "Did the cyber risk change?", [acme, other], words=(REFUSAL,), later=(f"- {COPY}\n- {theirs}",), yes=0.9)
    first, second = given[-1].text.split("\n")
    assert first.startswith(f'The Acme 2025 report says: "{COPY}" [') and second.startswith(f'The Other 2024 report says: "{theirs}" [')
    assert "each of the two reports" in sent[1]["messages"][-1]["content"]
    given, _ = ask(index, "Did the cyber risk change?", [acme, other], words=(REFUSAL,), later=(COPY,), yes=0.9)
    assert given[-1].refused_by == "qwen"


@pytest.mark.parametrize("newer_first", [False, True])
@pytest.mark.parametrize("copied, found", [
    (("STAFF_OLD", "STAFF_NEW"), True), (("STAFF_NEW", "STAFF_OLD"), True), (("STAFF_OLD",), False),
    (("STAFF_OLD", "STAFF_OLD"), True)])  # both reports may really say the same
def test_each_report_needs_a_line_of_its_own_whatever_their_order(index, tmp_path, newer_first, copied, found):
    said = {"STAFF_OLD": "We employed 42,000 people at the end of fiscal 2025.", "STAFF_NEW": "We employed 45,000 people at the end of fiscal 2026."}
    old = index.add(make_pdf(tmp_path / "old.pdf", [said["STAFF_OLD"] + FILLER]), "Acme", 2025)
    new = index.add(make_pdf(tmp_path / "new.pdf", [said["STAFF_NEW"] + " " + said["STAFF_OLD"] + FILLER]), "Acme", 2026)
    given, _ = ask(index, "Did staff numbers change?", [new, old] if newer_first else [old, new], words=(REFUSAL,), yes=0.9,
                   later=("\n".join(said[line] for line in copied),))
    assert (given[-1].refused_by is None) is found
    if found:
        lines = given[-1].text.split("\n")
        assert [line[:20] for line in lines] == (["The Acme 2026 report", "The Acme 2025 report"][:: 1 if newer_first else -1])
        assert "42,000" in next(line for line in lines if "2025 report" in line)
        assert ("45,000" in given[-1].text) is ("STAFF_NEW" in copied)


def test_the_refusal_stands_if_qwen_stops_during_the_second_look(index, acme, monkeypatch):
    def stop(self, messages):
        raise LLMError("Qwen stopped.")
    monkeypatch.setattr(LLMClient, "chance_of_yes", stop)
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=(REFUSAL,), later=(COPY,))
    assert (given[-1].text, given[-1].refused_by) == (REFUSAL, "qwen") and "stopped" in given[-1].second_look.problem


TABLE = "Item 8 Revenue " + "1,400 " * 50
DENIAL = "We do not believe, having taken advice " + "from counsel in many places " * 9 + "that "


@pytest.mark.parametrize("passage, copied, shown", [
    ("Sales are made without a licence to the U.S. Government and to Acme Inc. Limited there. Costs rose.", "sales are made without a licence",
     "Sales are made without a licence to the U.S. Government and to Acme Inc. Limited there."),
    (TABLE + "Revenue not yet earned was $684 billion. Costs rose.", "Revenue not yet earned was", "… Revenue not yet earned was $684 billion."),
    (DENIAL + "Microsoft misled investors about its sales. Costs rose.", "Microsoft misled investors about its sales", None),
    ("not misled investors about its cloud sales. Costs rose.", "misled investors about its cloud sales",
     "… not misled investors about its cloud sales."),
    ("Costs rose. We employed 45,000 people at the end of", "We employed 45,000 people", "We employed 45,000 people at the end of …")])
def test_a_quote_is_whole_or_shows_where_it_was_cut(passage, copied, shown):
    assert sentence_in(passage, copied) == shown


@pytest.mark.parametrize("title", ["Mr.", "Mrs.", "Ms.", "Dr."])
def test_a_quote_keeps_the_not_before_a_title(title):
    passage = f"The board did not ask {title} Smith to stay as chairman for another year."
    assert sentence_in(passage, "Smith to stay as chairman for another year") == passage


def test_an_abbreviation_is_not_a_second_sentence():
    assert not _says_more("The reports don't say how many U.S. staff there are.")
    assert not _says_more("The reports don't say how many U.K. staff there are.")
    assert not _says_more("The reports don't say what the U.S. Government bought.")
    assert _says_more("The reports don't say how many work in the U.S. The total is on page 4.")
    assert _says_more("The reports don't say. Costs rose.")


LONG = "Costs rose. Our sales\nwere $1,400 million (up 12%), [see 2]. Then " + "word " * 200 + "end."


def test_a_bullet_point_ends_the_sentence_and_is_not_shown():
    text = "• Gaming revenue rose 9%. Xbox hardware revenue decreased 13% on lower sales. • Search revenue rose."
    assert sentence_in(text, "Xbox hardware revenue decreased 13%") == "Xbox hardware revenue decreased 13% on lower sales."


@pytest.mark.parametrize("copied, shown", [
    ("our sales were 1,400 million", "Our sales were $1,400 million (up 12%), (see 2)."),  # the whole sentence, as the report has it
    ("Costs rose.", None),  # too short to place with confidence
    ("Our sales were 1,500 million", None), ("word word word word word", None)])  # not there; far too long to show
def test_the_reader_sees_the_sentence_as_the_passage_has_it(copied, shown):
    assert sentence_in(LONG, copied) == shown


def test_a_refusal_that_says_more_keeps_its_words(index, acme):
    reply = "The report does not mention the length of the warranty."
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=(reply,))
    assert given[-1].text == reply and given[-1].refused_by == "qwen"


def test_a_citation_to_a_passage_that_was_not_given_is_taken_out_of_the_text(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], words=("High [1, 7]", " and rising [8]."))
    assert given[-1].text == "High [1] and rising." and given[-1].checks.not_given == [7, 8]
    assert given[-1].reply == "High [1, 7] and rising [8]."


@pytest.mark.parametrize("reply, shown", [
    ("It is high ([7]).", "It is high."), ("High [1], [7].", "High [1]."), ("High, [7] and rising.", "High, and rising."), ("High [1-9].", "High [1, 2, 3]."), ("In [2025] it rose [1].", "In [2025] it rose [1]."),
    ("High [1] [7]", "High [1]")])
def test_taking_out_a_wrong_citation_leaves_the_rest_alone(index, acme, reply, shown):
    assert ask(index, "Is the cyber risk high?", [acme], words=(reply,))[0][-1].text == shown


def test_a_passage_without_room_counts_as_not_given(index, acme, monkeypatch):
    sizes = iter([1700, 1500])
    monkeypatch.setattr(LLMClient, "count_tokens", lambda self, messages: next(sizes))
    given, [sent] = ask(index, "Is the cyber risk high?", [acme], words=("High [1] [2] [3].",))
    answer = given[-1]
    [dropped] = answer.dropped
    assert len(answer.sources) == 2 and dropped not in answer.sources and len(given[0]) == 3
    assert answer.checks.not_given == [dropped.number] and f"[{dropped.number}]" not in answer.text
    assert f"[{dropped.number}] Acme" not in sent["messages"][1]["content"]


def test_nothing_close_enough_is_refused_without_asking_qwen(index, acme, monkeypatch):
    monkeypatch.setattr(answer_module, "CLOSE_ENOUGH", 100)
    given, sent = ask(index, "Is the cyber risk high?", [acme])
    assert given[-1].text == REFUSAL and given[-1].refused_by == "search" and sent == []
    assert len(given[-1].found) == 5 and given[-1].checks.cited == []


def test_one_close_passage_is_enough(index, tmp_path, monkeypatch):
    monkeypatch.setattr(answer_module, "CLOSE_ENOUGH", 1)
    mixed = index.add(make_pdf(tmp_path / "mixed.pdf", [PAGES[0], "Sales grew." + FILLER]), "Mixed", 2025)  # rated 5 and below 0
    given, sent = ask(index, "Is the cyber risk high?", [mixed])
    assert min(hit.score for hit in given[-1].found) < 1 and given[-1].refused_by is None and len(sent) == 1


def test_a_broad_comparison_is_asked_to_name_a_topic(index, acme, other):
    given, sent = ask(index, "What changed in the risks?", [acme, other])
    assert given[-1].refused_by == "topic" and "one topic" in given[-1].text and sent == []
    given, sent = ask(index, "What changed in the risks?", [acme])  # one report can answer this
    assert given[-1].refused_by is None and len(sent) == 1


@pytest.mark.parametrize("question, reports, message", [
    ("Is it high?", [], "Choose at least one report"), ("Is it high?", [999], "Choose at least one report"),
    ("  ", None, "Type a question")])
def test_mistakes_are_explained(index, acme, question, reports, message):
    assistant = Assistant(index, LLMClient("http://127.0.0.1:9"))
    with pytest.raises(ReportError, match=message):
        list(assistant.ask(question, [acme.id] if reports is None else reports))


def test_a_report_ticked_twice_is_searched_once(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme, acme])
    assert given[-1].report_ids == [acme.id] and len(given[0]) == 3


def test_a_reply_that_breaks_off_is_kept_and_marked_unfinished(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], mode="drop", words=("Yes", " it"))
    assert given[-1].text == "Yes it" and "ended early" in given[-1].unfinished


def test_a_reply_that_hits_the_limit_is_marked_unfinished(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], finish="length")
    assert "longest" in given[-1].unfinished


def test_an_unfinished_reply_is_never_a_refusal(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], mode="drop", words=("The reports do not say",))
    assert given[-1].refused_by is None and given[-1].unfinished


def test_a_refusal_that_hits_the_limit_is_not_a_refusal(index, acme):
    given, _ = ask(index, "Is the cyber risk high?", [acme], finish="length", words=("The reports do not say",))
    assert given[-1].refused_by is None


def test_a_reply_that_breaks_off_before_any_word_gives_the_real_problem(index, acme):
    with pytest.raises(LLMError, match="ended early"):
        ask(index, "Is the cyber risk high?", [acme], mode="drop", words=(" ",))


def test_an_empty_reply_is_an_error(index, acme):
    with pytest.raises(LLMError, match="gave no answer"):
        ask(index, "Is the cyber risk high?", [acme], words=())


def test_qwen_not_running_is_explained_after_the_sources(index, acme):
    parts = Assistant(index, LLMClient("http://127.0.0.1:9")).ask("Is the cyber risk high?", [acme.id])
    assert len(next(parts)) == 3
    with pytest.raises(LLMError, match="start_qwen.sh"):
        next(parts)
