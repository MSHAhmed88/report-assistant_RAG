"""Turns a PDF report into short passages that remember which page they came from."""
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# A page with less text than this is probably a picture, such as a scan or a cover.
LITTLE_TEXT = 100


class ReportError(Exception):
    """A problem described in words that can be shown to the user."""


@dataclass(frozen=True)
class Page:
    number: int        # position in the PDF, counting from 1; opens the right page in a viewer
    label: str | None  # the number printed on the page, such as "iv", which can differ
    text: str


@dataclass(frozen=True)
class Passage:
    page: int
    label: str | None
    text: str


def read_pages(pdf: Path) -> list[Page]:
    """The text of every page. Raises ReportError if the report can't be searched."""
    try:
        reader = PdfReader(pdf)
        locked = reader.is_encrypted and not reader.decrypt("")  # many reports open with an empty password
        texts = [] if locked else [page.extract_text() for page in reader.pages]
        labels = [] if locked else _labels(reader, len(texts))
    except Exception as e:  # a damaged PDF can fail in almost any way
        raise ReportError("This PDF could not be read. It may be damaged.") from e
    if locked:
        raise ReportError("This PDF is protected by a password.")
    if not texts:
        raise ReportError("This PDF could not be read. It has no pages.")
    if sum(len(text.strip()) < LITTLE_TEXT for text in texts) > len(texts) / 2:
        raise ReportError("This report is mostly pictures of text, which can't be searched yet.")
    return [Page(i, label, text) for i, (label, text) in enumerate(zip(labels, texts), start=1)]


def _labels(reader: PdfReader, count: int) -> list[str | None]:
    try:
        labels = list(reader.page_labels)
    except Exception:  # broken page labels are no reason to refuse a readable report
        labels = []
    return labels if len(labels) == count else [None] * count


def split_pages(pages: list[Page], count_tokens: Callable[[str], int], limit: int = 250,
                overlap: int = 40) -> list[Passage]:
    """Cut each page into passages of whole sentences, none longer than limit tokens.

    Each passage starts with the end of the one before, so an idea that crosses a cut isn't lost.
    """
    return [Passage(page.number, page.label, text)
            for page in pages for text in _split(" ".join(page.text.split()), count_tokens, limit, overlap)]


def _split(text: str, count_tokens: Callable[[str], int], limit: int, overlap: int) -> list[str]:
    def fits(sentences: list[str], most: int) -> bool:
        return count_tokens(" ".join(sentences)) <= most

    passages, current = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", text) if text else []:
        for piece in _shorten(sentence, count_tokens, limit):
            if current and not fits([*current, piece], limit):
                passages.append(" ".join(current))
                while current and not (fits(current, overlap) and fits([*current, piece], limit)):
                    current = current[1:]
            current = [*current, piece]
    return [*passages, " ".join(current)] if current else passages


def _shorten(text: str, count_tokens: Callable[[str], int], limit: int) -> list[str]:
    """Halve a sentence that is too long by itself until every piece fits, between words if possible."""
    if count_tokens(text) <= limit or len(text) < 2:
        return [text]
    words = text.split()
    if len(words) > 1:
        halves = " ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])
    else:  # one enormous "word", such as the row of dots in a table of contents
        halves = text[:len(text) // 2], text[len(text) // 2:]
    return [piece for half in halves for piece in _shorten(half, count_tokens, limit)]
