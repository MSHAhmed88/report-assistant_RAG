"""Turns a PDF report into short passages that remember which page they came from."""
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader, apply_configuration
from pypdf.generic import DictionaryObject, NullObject

# A page with less text than this is probably a picture, such as a scan or a cover.
LITTLE_TEXT = 100

# pypdf's own limit is 100,000, to stop harmful files using up memory. Some genuine reports need a little more.
LONGEST_LIST = 1_000_000

# The longest passage, and how much of it may be repeated in the next one, in tokens
LIMIT = 250
OVERLAP = 40

DAMAGED = "This PDF could not be read. It may be damaged."

# Fonts can store pairs such as "fi" as a single character.
JOINED_LETTERS = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
                                "\ufb05": "st", "\ufb06": "st"})

log = logging.getLogger(__name__)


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
    """The text of every page. Raises ReportError if the report can't be searched.

    A damaged page is kept, with no text, so that the pages after it keep their numbers.
    """
    with apply_configuration(array_maximum_element_count=LONGEST_LIST):
        return _read_pages(pdf)


def _read_pages(pdf: Path) -> list[Page]:
    try:
        reader = PdfReader(pdf)
        locked = reader.is_encrypted and not reader.decrypt("")  # many reports open with an empty password
        pdf_pages = [] if locked else list(reader.pages)
    except OSError:  # such as a wrong file name, which says nothing about the PDF itself
        raise
    except Exception as e:  # a damaged PDF can fail in almost any way
        raise ReportError(DAMAGED) from e
    if locked:
        raise ReportError("This PDF is protected by a password.")
    if not pdf_pages:
        raise ReportError("This PDF could not be read. It has no pages.")

    texts, damaged = [], 0
    for number, page in enumerate(pdf_pages, start=1):
        try:
            texts.append(_tidy(page.extract_text()))
        except Exception as e:
            log.warning("%s: page %d could not be read and won't be searched (%s)", pdf.name, number, e)
            texts.append("")
            damaged += 1
    if damaged > len(texts) / 2:
        raise ReportError(DAMAGED)
    if sum(len(text.strip()) < LITTLE_TEXT for text in texts) > len(texts) / 2:
        raise ReportError("This report is mostly pictures of text, which can't be searched yet.")
    return [Page(i, label, text) for i, (label, text) in enumerate(zip(_labels(reader, len(texts)), texts), start=1)]


def _tidy(text: str) -> str:
    """Make words searchable: spell out joined letters, rejoin "long-term", and replace unusable characters."""
    text = text.translate(JOINED_LETTERS).replace("\x00", " ").encode("utf-8", "replace").decode("utf-8")
    return re.sub(r"(?<=\w)-\n(?=\w)", "-", text)  # "long-" at the end of a line and "term" on the next


def _labels(reader: PdfReader, count: int) -> list[str | None]:
    """The printed page numbers, or None for each page if the PDF doesn't record them."""
    try:
        # Without this check, pypdf makes up "1", "2", "3"...
        recorded = isinstance(reader.root_object.get("/PageLabels", NullObject()).get_object(), DictionaryObject)
        labels = list(reader.page_labels) if recorded else []
    except Exception:  # broken page labels are no reason to refuse a readable report
        labels = []
    return labels if len(labels) == count else [None] * count


def split_pages(pages: list[Page], count_tokens: Callable[[str], int], limit: int = LIMIT,
                overlap: int = OVERLAP) -> list[Passage]:
    """Cut each page into passages of whole sentences, none longer than limit tokens.

    Where its last sentences are short enough, a passage's end is repeated at the start of the next one,
    so an idea that crosses the cut isn't lost.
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
