"""Adds, removes and searches reports, keeping SQLite and ChromaDB in step.

The two can't share one transaction, so SQLite is the record of what exists. Anything found only in ChromaDB
or only in the documents folder was left by a crash, and is cleared when the index is next opened.
For the same reason only one program may use a folder at a time.
"""
import hashlib
import re
import shutil
import threading
from dataclasses import replace
from pathlib import Path

from rag.ingest import ReportError, read_pages, split_pages
from rag.keywords import Hit, PassageStore, Report, useful_words
from rag.vectors import VectorStore

METHODS = ("keyword", "meaning", "both", "reranked")
# Each step up had to find more than the simpler one before it, by a rule set before its scores were seen.
# Of 30 questions about one report: keyword 17, meaning 21, both 22, reranked 25. Of 10 comparisons: 6, 7, 7 and 8.
DEFAULT_METHOD = "reranked"
CANDIDATES = 20  # taken from each search before combining them
RERANKED = 10  # read again by the re-ranker. On the practice questions 20 did no better and took twice as long
LEGAL_ENDINGS = {"inc", "corp", "corporation", "co", "company", "plc", "ltd", "limited", "holdings", "group"}


def without_company(question: str, companies: set[str]) -> str:
    """Leave the company's name out of a question about that company alone.

    Every passage is about the company already, so its name says nothing about which one is best. It does harm:
    it pulls the search towards general descriptions of the company and away from the subject of the question.
    """
    if len(companies) != 1:  # with two companies, the names say which one is meant
        return question
    words = next(iter(companies)).split()
    endings = []
    while len(words) > 1 and words[-1].strip(".,").lower() in LEGAL_ENDINGS:
        endings.insert(0, words.pop())
    if not words:
        return question
    name = r"\s+".join(map(re.escape, words)) + "".join(
        rf"(?:\s+{re.escape(ending.rstrip('.'))}\.?)?" for ending in endings)
    # Not before a number, because "Microsoft 365" is a product. "Microsoft's 2025 revenue" is fine to shorten.
    topic = re.sub(rf"(?<!\w){name}(?:['’]s(?!\w)|(?!\w|['’]s|[\s-]+\d))", " ", question, flags=re.IGNORECASE)
    return " ".join(topic.split()) if useful_words(topic) else question


def fuse(rankings: list[list[Hit]], limit: int, k: int = 60) -> list[Hit]:
    """Combine lists by position, because their scores can't be compared. Being in both lists counts for most.

    This is reciprocal rank fusion, and 60 is the value it is normally used with.
    """
    scores, found = {}, {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.passage_id] = scores.get(hit.passage_id, 0) + 1 / (k + rank)
            found.setdefault(hit.passage_id, hit)
    best = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [replace(found[passage_id], score=scores[passage_id]) for passage_id in best]


class ReportIndex:
    def __init__(self, folder: Path, embedder, reranker=None):
        self.folder = Path(folder)
        self.embedder = embedder
        self.reranker = reranker
        (self.folder / "index").mkdir(parents=True, exist_ok=True)
        (self.folder / "documents").mkdir(exist_ok=True)
        self.passages = PassageStore(self.folder / "index" / "reports.db")
        self.vectors = VectorStore(self.folder / "index" / "chroma")
        self._changing = threading.Lock()  # one change at a time, including clearing up; searches don't wait
        self._incomplete = self._tidy_up()

    def add(self, pdf: Path, company: str, year: int) -> Report:
        """Read a PDF and make it searchable. If anything fails, nothing is kept."""
        pdf = Path(pdf)
        sha256 = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if copy := self.passages.find_copy(sha256):
            raise ReportError(f"This report has already been added, as {copy.company} {copy.year}.")
        pages = read_pages(pdf)
        passages = split_pages(pages, self.embedder.count_tokens)
        embeddings = self.embedder.embed_passages([passage.text for passage in passages])

        with self._changing:
            report = None
            try:
                with self.passages.transaction() as connection:
                    report, ids = self.passages.add(connection, company, year, len(pages), sha256, passages)
                    shutil.copyfile(pdf, self.pdf_path(report.id))
                    self.vectors.remove(report.id)  # an earlier add with this id may have failed to clear up
                    self.vectors.add(report.id, ids, embeddings)
            except BaseException:
                if report:  # SQLite has undone its part
                    self._remove_files(report.id)
                raise
            return report

    def reports(self) -> list[Report]:
        return self.passages.reports()

    def remove(self, report_id: int) -> None:
        with self._changing:
            self.passages.remove(report_id)  # first, so the report is gone even if the rest is interrupted
            self._incomplete.discard(report_id)
            self._remove_files(report_id)

    def pdf_path(self, report_id: int) -> Path:
        return self.folder / "documents" / f"{report_id}.pdf"

    def search(self, question: str, report_ids: list[int], limit: int, method: str = DEFAULT_METHOD) -> list[Hit]:
        if method == "keyword":
            return self.search_keywords(question, report_ids, limit)
        if method == "meaning":
            return self.search_meaning(question, report_ids, limit)
        if method == "both":
            return fuse([self.search_keywords(question, report_ids, CANDIDATES),
                         self.search_meaning(question, report_ids, CANDIDATES)], limit)
        if method == "reranked":
            return self._rerank(question, report_ids, limit)
        raise ValueError(f"Unknown search method: {method}")

    def _rerank(self, question: str, report_ids: list[int], limit: int) -> list[Hit]:
        if self.reranker is None:
            raise ValueError("This index was opened without a re-ranker")
        hits = self.search(question, report_ids, RERANKED, "both")
        if not hits:
            return []
        scores = self.reranker.rate(self.topic(question, report_ids), [hit.text for hit in hits])
        rated = [replace(hit, score=float(score)) for hit, score in zip(hits, scores)]
        return sorted(rated, key=lambda hit: hit.score, reverse=True)[:limit]

    def search_keywords(self, question: str, report_ids: list[int], limit: int) -> list[Hit]:
        self._check(report_ids)
        return self.passages.search(self.topic(question, report_ids), report_ids, limit)

    def search_meaning(self, question: str, report_ids: list[int], limit: int) -> list[Hit]:
        """The passages closest in meaning to the question, even if they share no words with it."""
        self._check(report_ids)
        if not question.strip() or not report_ids:
            return []
        embedding = self.embedder.embed_question(self.topic(question, report_ids))
        while True:
            # A report being removed leaves SQLite first, so ChromaDB may still offer its passages for a moment
            existing = self._existing(report_ids)
            closest = self.vectors.closest(embedding, existing, limit)
            saved = self.passages.get([passage_id for passage_id, _ in closest])
            if self._existing(report_ids) == existing:  # nothing was removed while searching
                return [Hit(passage_id, *saved[passage_id], similarity) for passage_id, similarity in closest
                        if passage_id in saved]

    def topic(self, question: str, report_ids: list[int]) -> str:
        """The question as it is searched for."""
        return without_company(question, {report.company for report in self.reports() if report.id in report_ids})

    def _existing(self, report_ids: list[int]) -> list[int]:
        return [report.id for report in self.reports() if report.id in report_ids]

    def _check(self, report_ids: list[int]) -> None:
        for report in self.reports() if self._incomplete.intersection(report_ids) else []:
            if report.id in self._incomplete and report.id in report_ids:
                raise ReportError(f"Part of {report.company} {report.year} is missing. Remove it, then add it again.")

    def _remove_files(self, report_id: int) -> None:
        """Clear everything about a report that isn't in SQLite."""
        try:
            self.vectors.remove(report_id)
        finally:
            self.pdf_path(report_id).unlink(missing_ok=True)

    def _tidy_up(self) -> set[int]:
        """Clear what a crash left behind. Returns the reports that have lost their PDF or some embeddings."""
        known, embedded = {report.id: report.passages for report in self.reports()}, self.vectors.counts()
        saved = {int(file.stem) for file in (self.folder / "documents").glob("*.pdf")
                 if re.fullmatch("[0-9]+", file.stem)}
        for report_id in (embedded.keys() | saved) - known.keys():
            self._remove_files(report_id)
        return {report_id for report_id, passages in known.items()
                if embedded.get(report_id) != passages or report_id not in saved}
