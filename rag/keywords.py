"""SQLite: the record of which reports exist, the text of their passages, and keyword search."""
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from rag.ingest import Passage, ReportError

# AUTOINCREMENT means a removed report's ids are never given to another one, so nothing left over can match it.
# The ids of a report that failed to save are given out again, so ReportIndex.add clears them before using them.
# "porter" treats words such as "risk" and "risks" as the same.
TABLES = """
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT, company TEXT NOT NULL, year INTEGER NOT NULL,
    pages INTEGER NOT NULL, passages INTEGER NOT NULL, sha256 TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, report_id INTEGER NOT NULL REFERENCES reports(id),
    page INTEGER NOT NULL, label TEXT, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS passages_by_report ON passages(report_id);
CREATE VIRTUAL TABLE IF NOT EXISTS passage_words USING fts5(text, tokenize='porter unicode61');
"""

# Words that are in nearly every question and passage, so they say nothing about which passage is best.
COMMON_WORDS = set("""
a about an and any are as at be been by can could did do does for from had has have how i if in into is it its many
me much of on or s say says t tell than that the their them there these they this those to was we were what when
where which who whose why will with would you your
""".split())


LOCK_WAIT = 5  # seconds to wait while another connection is saving


@dataclass(frozen=True)
class Report:
    id: int
    company: str
    year: int
    pages: int
    passages: int


@dataclass(frozen=True)
class Hit:
    passage_id: int
    report_id: int
    page: int
    label: str | None
    text: str
    score: float  # higher is always better


def useful_words(question: str) -> list[str]:
    words = dict.fromkeys(re.findall(r"[^\W_]+", question.lower()))  # each word once, because repeats are very slow
    return [word for word in words if word not in COMMON_WORDS]


class PassageStore:
    """Opens a connection for each operation, because the page uses several threads."""

    def __init__(self, db: Path):
        self.db = db
        with self.transaction() as connection:
            for statement in TABLES.split(";"):
                connection.execute(statement)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Everything done with this connection is saved together at the end, or not at all."""
        connection = self._connect()
        try:
            # Otherwise a very long report fills the cache, and everyone else has to wait until it is all saved
            connection.execute("PRAGMA cache_spill = OFF")
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            self.commit(connection)
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def commit(self, connection: sqlite3.Connection) -> None:
        connection.commit()

    def add(self, connection: sqlite3.Connection, company: str, year: int, pages: int, sha256: str,
            passages: list[Passage]) -> tuple[Report, list[int]]:
        """Returns the new report and the ids of its passages, in order."""
        try:
            report_id = connection.execute(
                "INSERT INTO reports (company, year, pages, passages, sha256) VALUES (?, ?, ?, ?, ?)",
                (company, year, pages, len(passages), sha256)).lastrowid
        except sqlite3.IntegrityError as e:  # another add saved the same PDF a moment ago
            raise ReportError("This report has already been added.") from e
        ids = []
        for passage in passages:
            ids.append(connection.execute("INSERT INTO passages (report_id, page, label, text) VALUES (?, ?, ?, ?)",
                                          (report_id, passage.page, passage.label, passage.text)).lastrowid)
            connection.execute("INSERT INTO passage_words (rowid, text) VALUES (?, ?)", (ids[-1], passage.text))
        return Report(report_id, company, year, pages, len(passages)), ids

    def remove(self, report_id: int) -> None:
        with self.transaction() as connection:
            connection.execute("DELETE FROM passage_words WHERE rowid IN (SELECT id FROM passages WHERE report_id = ?)",
                               (report_id,))
            connection.execute("DELETE FROM passages WHERE report_id = ?", (report_id,))
            connection.execute("DELETE FROM reports WHERE id = ?", (report_id,))

    def reports(self) -> list[Report]:
        return [Report(*row) for row in
                self._read("SELECT id, company, year, pages, passages FROM reports ORDER BY company, year, id")]

    def pages_with_text(self, report_id: int) -> int:
        """How many of a report's pages can be searched."""
        return self._read("SELECT COUNT(DISTINCT page) FROM passages WHERE report_id = ?", (report_id,))[0][0]

    def find_copy(self, sha256: str) -> Report | None:
        """The report already added from an identical PDF, if there is one."""
        rows = self._read("SELECT id, company, year, pages, passages FROM reports WHERE sha256 = ?", (sha256,))
        return Report(*rows[0]) if rows else None

    def search(self, question: str, report_ids: list[int], limit: int) -> list[Hit]:
        """The passages that best match any useful word in the question."""
        words = useful_words(question)
        if not words or not report_ids:
            return []
        # Quoted, so that words such as AND and NEAR aren't read as commands. bm25 is lower for better matches.
        query = " OR ".join(f'"{word}"' for word in words)
        return [Hit(*row) for row in self._read(
            f"""SELECT p.id, p.report_id, p.page, p.label, p.text, -bm25(passage_words) AS score
                FROM passage_words JOIN passages p ON p.id = passage_words.rowid
                WHERE passage_words MATCH ? AND p.report_id IN ({", ".join("?" * len(report_ids))})
                ORDER BY score DESC, p.id LIMIT ?""", (query, *report_ids, limit))]

    def get(self, passage_ids: list[int]) -> dict[int, tuple[int, int, str | None, str]]:
        """Report id, page, label and text of each passage. Any that don't exist are left out."""
        marks = ", ".join("?" * len(passage_ids))
        rows = self._read(f"SELECT id, report_id, page, label, text FROM passages WHERE id IN ({marks})", (*passage_ids,))
        return {row[0]: row[1:] for row in rows}

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None: transactions start and end only where this file says so
        return sqlite3.connect(self.db, timeout=LOCK_WAIT, isolation_level=None)

    def _read(self, sql: str, values: tuple = ()) -> list[tuple]:
        connection = self._connect()
        try:
            return connection.execute(sql, values).fetchall()
        finally:
            connection.close()
