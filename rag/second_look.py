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
# ones that a sentence did answer (0.33 or more). That gap is narrow, so some mistakes on either side are likely.
SURE_ENOUGH = 0.32
COPY_LIMIT = 200  # tokens
SHORTEST = 4  # words. Fewer could be found almost anywhere
LONGEST = 600  # characters. More is a table, or a passage without full stops
LONGEST_START = 200  # characters before the copied words. More is a table or headings, not the start of the sentence

SENTENCE_END = re.compile(r"(?:[.!?][\"”’)\]]*|•)\s+(?=[\"“(•]?[A-Z0-9])")


@dataclass(frozen=True)
class SecondLook:
    copied: str  # exactly what Qwen wrote
    chance: float | None = None  # of "yes, this answers the question". None if no sentence was found in a passage
    problem: str | None = None  # why it stopped early


def look_again(client: LLMClient, question: str, messages: list[dict], reply: str, sources: "list[Source]",
               sampling: Sampling) -> tuple[SecondLook, str | None]:
    """What happened, and the answer to show in place of the refusal, if there is one."""
    reports = list(dict.fromkeys(source.report for source in sources))
    ask = {"role": "user", "content": TWO if len(reports) == 2 else ONE}
    copied, chance = "", None
    try:
        for piece in client.stream_chat([*messages, {"role": "assistant", "content": reply}, ask], sampling, COPY_LIMIT):
            copied += piece
        found = _find(copied, sources, reports)
        if not found:
            return SecondLook(copied), None
        text = " ".join(sentence for _, sentence in found)
        chance = client.chance_of_yes([{"role": "user", "content": ANSWERS_IT.format(question=question, text=text)}])
    except LLMError as error:  # there is an answer already, so a problem here must not lose it
        return SecondLook(copied, chance, str(error)), None
    if chance < SURE_ENOUGH:
        return SecondLook(copied, chance), None
    return SecondLook(copied, chance), "\n".join(
        f'The {source.report.company} {source.report.year} report says: "{sentence}" [{source.number}]' for source, sentence in found)


def _find(copied: str, sources: "list[Source]", reports: list) -> "list[tuple[Source, str]]":
    """One sentence, or one from each of two reports. Nothing if either has none."""
    lines = [re.sub(r"^\W*\[\d\]|\[\d\]\W*$", "", line.strip()) for line in copied.splitlines()]
    places = [(source, sentence, line) for line in lines for source in sources
              if (sentence := sentence_in(source.hit.text, line))]
    if len(reports) != 2:
        return [place[:2] for place in places[:1]]
    chosen, used = [], set()
    for report in reports:
        # Both reports may contain the same sentence, so a line that isn't used yet comes first
        mine = sorted((place for place in places if place[0].report == report), key=lambda place: place[2] in used)
        if not mine:
            return []
        source, sentence, line = mine[0]
        chosen.append((source, sentence))
        used.add(line)
    return chosen


def sentence_in(passage: str, copied: str) -> str | None:
    """The whole sentence that these words come from, as the passage has it, or None if they aren't there."""
    words = re.findall(r"\w+", copied.lower())
    if len(words) < SHORTEST:
        return None
    match = re.search(r"\b" + r"\W+".join(map(re.escape, words)) + r"\b", passage, re.IGNORECASE)
    if not match:
        return None
    # The rest of the sentence is shown too, because it could change what the copied part means
    start = max((end.end() for end in SENTENCE_END.finditer(passage, 0, match.start() + 1) if end.end() <= match.start()), default=0)
    if match.start() - start > LONGEST_START and match[0][0].isupper():
        start = match.start()
    after = SENTENCE_END.search(passage, match.end())
    sentence = " ".join(passage[start:after.start() + len(after[0].rstrip()) if after else len(passage)].split()).rstrip("• ")
    return sentence.replace("[", "(").replace("]", ")") if len(sentence) <= LONGEST else None
