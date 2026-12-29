"""A second look when Qwen says that the reports don't say, because it often has the answer in front of it.

Qwen is better at finding the closest sentence than at deciding whether to refuse. So it copies that sentence, code finds
the same words in a passage, and a separate yes-or-no question decides whether they answer the question. The reader sees
the report's own sentence, never Qwen's copy, so nothing can be reworded wrongly.
"""
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shared.llm_client import LLMClient, LLMError, Sampling

if TYPE_CHECKING:
    from rag.answer import Source  # which needs this file

ONE = ("Look again. Copy the one sentence from the passages that comes closest to answering the question, word for word. "
       "Write nothing else.")
TWO = ("Look again. From each of the two reports, copy the one sentence that comes closest to answering the question, word "
       "for word, each on its own line. Write nothing else.")
ANSWERS_IT = "Question: {question}\n\nText from a report: {text}\n\nDoes this text state the answer to the question? Reply with only yes or no."
# The least chance of "yes". Halfway between the practice questions that the reports don't answer (0.31 or less) and the
# ones that a sentence did answer (0.33 or more). That gap is narrow, and it was measured on the words that Qwen copied, not
# on the whole sentences that are judged now. So some mistakes on either side are likely.
SURE_ENOUGH = 0.32
COPY_LIMIT = 200  # tokens
SHORTEST = 4  # words. Fewer could be found almost anywhere
LONGEST = 600  # characters. More is a table, or a passage without full stops
LONGEST_START = 200  # characters before the copied words. More is a table or headings, not the start of the sentence

NEGATIVE = re.compile(r"\b(?:not|no|never|neither|nor|none|without|unless|if|cannot)\b|n['’]t\b", re.IGNORECASE)
SENTENCE_END = re.compile(
    r"(?:(?<!\bU\.S)(?<!\bU\.K)(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)"
    r"(?<!\bNo)(?<!\bv)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)[.!?][\"”’)\]]*|•)\s+(?=[\"“(•]?[A-Z0-9])")


@dataclass(frozen=True)
class SecondLook:
    copied: str  # exactly what Qwen wrote
    judged: str | None = None  # the sentences found in the passages
    chance: float | None = None  # of "yes, this answers the question". None if no sentence was found in a passage
    problem: str | None = None  # why it stopped early


def look_again(client: LLMClient, question: str, messages: list[dict], reply: str, sources: "list[Source]",
               sampling: Sampling) -> tuple[SecondLook, str | None]:
    """What happened, and the answer to show in place of the refusal, if there is one."""
    reports = list(dict.fromkeys(source.report for source in sources))
    ask = {"role": "user", "content": TWO if len(reports) == 2 else ONE}
    copied, text, chance = "", None, None
    try:
        for piece in client.stream_chat([*messages, {"role": "assistant", "content": reply}, ask], sampling, COPY_LIMIT):
            copied += piece
        found = _find(copied, sources, reports)
        if not found:
            return SecondLook(copied), None
        text = " ".join(sentence for _, sentence in found)
        chance = client.chance_of_yes([{"role": "user", "content": ANSWERS_IT.format(question=question, text=text)}])
    except LLMError as error:  # there is an answer already, so a problem here must not lose it
        return SecondLook(copied, text, chance, str(error)), None
    if chance < SURE_ENOUGH:
        return SecondLook(copied, text, chance), None
    return SecondLook(copied, text, chance), "\n".join(
        f'The {source.report.company} {source.report.year} report says: "{sentence}" [{source.number}]' for source, sentence in found)


def _find(copied: str, sources: "list[Source]", reports: list) -> "list[tuple[Source, str]]":
    """One sentence, or one from each of two reports. Nothing if either has none."""
    lines = [re.sub(r"^\W*\[\d\]|\[\d\]\W*$", "", line.strip()) for line in copied.splitlines()]
    places = [(source, sentence, line) for line, text in enumerate(lines) for source in sources
              if (sentence := sentence_in(source.hit.text, text))]
    if len(reports) != 2:
        return [place[:2] for place in places[:1]]
    # Both reports may contain the same line, so the report with fewer lines to choose from chooses first
    chosen, used = {}, set()
    for mine in sorted(([place for place in places if place[0].report == report] for report in reports),
                       key=lambda mine: len({place[2] for place in mine})):
        source, sentence, line = next((place for place in mine if place[2] not in used), (None, None, None))
        if source is None:
            return []
        chosen[source.report] = (source, sentence)
        used.add(line)
    return [chosen[report] for report in reports]


def sentence_in(passage: str, copied: str) -> str | None:
    """The whole sentence that these words come from, as the passage has it, or None if they aren't there.

    "…" shows where it was cut, by us or by the passage.
    """
    words = re.findall(r"\w+", copied.lower())
    if len(words) < SHORTEST:
        return None
    match = re.search(r"\b" + r"\W+".join(map(re.escape, words)) + r"\b", passage, re.IGNORECASE)
    if not match:
        return None
    # The rest of the sentence is shown too, because it could change what the copied part means
    start = max((end.end() for end in SENTENCE_END.finditer(passage, 0, match.start() + 1) if end.end() <= match.start()), default=0)
    cut = start == 0 and passage.lstrip()[0].islower()
    if match.start() - start > LONGEST_START and match[0][0].isupper():
        if NEGATIVE.search(passage, start, match.start()):  # without it, the quote could say the opposite
            return None
        start, cut = match.start(), True
    after = SENTENCE_END.search(passage, match.end() - 1)
    sentence = " ".join(passage[start:after.start() + len(after[0].rstrip()) if after else len(passage)].split()).rstrip("• ")
    if len(sentence) > LONGEST:
        return None
    whole = re.search(r"[.!?][\"”’)\]]*$", sentence) or after
    return ("… " if cut else "") + sentence.replace("[", "(").replace("]", ")") + ("" if whole else " …")
