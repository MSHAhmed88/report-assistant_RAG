"""Keeps a record of each question: what was found, what Qwen was given, what it wrote, and how long each step took.

The record on this PC comes first. A copy goes to Langfuse, if there are keys for it, where a wrong answer can be followed
back to its cause. A problem with Langfuse never spoils an answer.
"""
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from langfuse import Langfuse

from rag.answer import CONTEXT, REPLY, Answer, Source, build_messages

ENV = Path(__file__).resolve().parent.parent / ".env"
KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
TO_DELETE = "to-delete.json"  # the id of each copy that Langfuse must delete, and when it was sent
SETTLED = 600  # seconds. A copy may take a while to arrive, so a newer one is deleted again at the next start
DAMAGED = "to-delete.damaged"
log = logging.getLogger(__name__)


def connect(env: Path = ENV) -> Langfuse | None:
    """A Langfuse client, or None if there are no keys."""
    settings = {**dotenv_values(env), **os.environ}
    missing = [key for key in KEYS if not settings.get(key)]
    if len(missing) == len(KEYS):
        return None
    if missing:
        raise ValueError(f"{missing[0]} is missing from .env")
    return Langfuse(public_key=settings[KEYS[0]], secret_key=settings[KEYS[1]],
                    base_url=settings.get("LANGFUSE_BASE_URL") or None, timeout=20)


class Traces:
    def __init__(self, folder: Path, client: Langfuse | None):
        self.folder = folder
        self.client = client
        self._files = threading.Lock()  # held only for quick work on this PC, because saving an answer waits for it
        self._deleting = threading.Lock()  # held while Langfuse is asked, so that it is asked once at a time
        folder.mkdir(parents=True, exist_ok=True)

    def save(self, answer: Answer) -> str:
        """Save a record here, then send a copy. Returns its id, which is the same in both places."""
        id = uuid4().hex
        try:
            # Noted before it is sent, so that a crash in between can't leave a copy that nobody knows about
            with self._files:
                _write(self.folder / f"{id}.json", {"id": id, "sent": time.time() if self.client else None, **_describe(answer)})
        except (OSError, ValueError) as error:  # a ValueError is text that can't be written, such as half an emoji
            log.warning("The record of this question was not saved: %s", type(error).__name__)
            return id
        if self.client:
            try:
                self._send(id, answer)
            except Exception as error:  # only its type, because the message could contain a key
                log.warning("The record of this question was not sent to Langfuse: %s", type(error).__name__)
        return id

    def remove_report(self, report_id: int) -> None:
        """Delete the records here of questions about a report, and note which copies finish_deleting must delete."""
        self._remove(lambda about: report_id in about)

    def keep_only(self, report_ids: Collection[int]) -> None:
        """Do the same for every report that is no longer there."""
        self._remove(lambda about: not about <= set(report_ids))

    def finish_deleting(self) -> str | None:
        """Delete the noted copies from Langfuse. Returns a message if that has to wait, or can't be done.

        This can take most of a minute without internet, so the page must not wait for it.
        """
        with self._deleting:
            with self._files:
                waiting = self._waiting()
            if waiting:
                try:
                    if self.client:
                        self.client.flush()  # so that copies still on their way arrive before they are deleted
                        self.client.api.trace.delete_multiple(trace_ids=list(waiting))
                except Exception as error:
                    log.warning("Copies were not deleted from Langfuse: %s", type(error).__name__)
                    return _explain(len(waiting), getattr(error, "status_code", None))
                if self.client is None:
                    return _explain(len(waiting), None, no_keys=True)
            with self._files:  # another report may have been removed in the meantime, so the note is read again
                done = {id for id, sent in waiting.items() if time.time() - sent >= SETTLED}
                self._note({id: sent for id, sent in self._waiting().items() if id not in done})
                damaged = self.folder / DAMAGED
                if damaged.exists():
                    damaged.unlink()
                    return ("The list of copies to delete from Langfuse could not be read. "
                            "Please look there for questions about reports you have removed.")
        return None

    def _remove(self, unwanted: Callable[[set[int]], bool]) -> None:
        with self._files:
            files, copies = list(self.folder.glob("*.new")), {}  # a .new file is one that a crash left half written
            for file in self.folder.glob("*.json"):
                if file.name == TO_DELETE:
                    continue
                try:
                    trace = json.loads(file.read_text(encoding="utf-8"))
                    # Not only the reports it quotes: a question that was refused before any search quotes none
                    about, sent = {*trace["reports"], *(hit["report_id"] for hit in trace["found"])}, trace["sent"]
                except (OSError, ValueError, KeyError, TypeError):  # nobody can tell what it is about, so it goes too
                    files.append(file)
                    copies[file.stem] = time.time()
                    continue
                if unwanted(about):
                    files.append(file)
                    if sent:
                        copies[file.stem] = sent
            if copies:  # noted first, or a crash could lose track of them
                self._note(self._waiting() | copies)
            for file in files:
                file.unlink(missing_ok=True)

    def _waiting(self) -> dict[str, float]:
        file = self.folder / TO_DELETE
        try:
            return {id: float(sent) for id, sent in json.loads(file.read_text(encoding="utf-8")).items()}
        except FileNotFoundError:
            return {}
        except (ValueError, AttributeError, TypeError):
            file.replace(self.folder / DAMAGED)  # finish_deleting tells the user
            return {}

    def _note(self, copies: dict[str, float]) -> None:
        if copies:
            _write(self.folder / TO_DELETE, copies)
        else:
            (self.folder / TO_DELETE).unlink(missing_ok=True)

    def _send(self, id: str, answer: Answer) -> None:
        """Only puts the copy in a queue. Langfuse's own thread sends it, so the answer isn't held up.

        Langfuse can't be told when a step started, only when it ended. So every step starts now and lasts as long as it
        really did.
        """
        now, record = time.time_ns(), _describe(answer)
        searched, total = answer.seconds["search"], answer.seconds["total"]

        def after(seconds: float) -> int:
            return now + round(seconds * 1_000_000_000)

        trace = self.client.start_observation(
            trace_context={"trace_id": id}, name="Question", input={"question": answer.question, "reports": record["reports"]},
            output=answer.text, metadata={**record["checks"], "refused_by": answer.refused_by, "unfinished": answer.unfinished,
                                          "dropped": [source.name for source in answer.dropped], "seconds": answer.seconds})
        if searched is not None:
            trace.start_observation(name="Search", as_type="retriever", input=answer.question, output=record["found"]).end(
                end_time=after(searched))
        if answer.stats:
            again = answer.seconds.get("second_look") or 0
            first = datetime.fromtimestamp(after(answer.stats.first_word_seconds) / 1_000_000_000, UTC)
            trace.start_observation(
                name="Qwen", as_type="generation", input=build_messages(answer.question, answer.sources), output=answer.reply,
                model=answer.stats.model, model_parameters={"temperature": 0, "max_tokens": REPLY, "context": CONTEXT},
                usage_details={"input": (answer.stats.read_tokens or 0) + (answer.stats.reused_tokens or 0),
                               "output": answer.stats.tokens},
                completion_start_time=first).end(end_time=after(total - searched - again))
            if answer.second_look:
                trace.start_observation(name="Second look", as_type="generation", input=answer.question, model=answer.stats.model,
                                        output=record["second_look"]).end(end_time=after(again))
        trace.end(end_time=after(total))


def _explain(copies: int, status: int | None, no_keys: bool = False) -> str:
    questions = "1 question" if copies == 1 else f"{copies} questions"
    if no_keys:
        solution = "There are no Langfuse keys in .env, so they can't be deleted. Put them back, or delete the copies there."
    elif status == 401:
        solution = "It refused the keys in .env. Check them, or delete the copies there."
    elif status == 403:
        solution = "Its key isn't allowed to delete them. Put a key with Full access in .env, or delete the copies there."
    else:
        solution = "They will be deleted when the app next starts and can reach it."
    return f"Langfuse still has copies of {questions} about removed reports. {solution}"


def _describe(answer: Answer) -> dict:
    return {
        "time": datetime.now(UTC).isoformat(timespec="seconds"), "question": answer.question, "reports": answer.report_ids,
        "text": answer.text, "reply": answer.reply, "refused_by": answer.refused_by, "unfinished": answer.unfinished, "checks": asdict(answer.checks),
        "found": [{"passage_id": hit.passage_id, "report_id": hit.report_id, "page": hit.page, "score": hit.score}
                  for hit in answer.found],
        "sources": [_passage(source) for source in answer.sources], "dropped": [_passage(source) for source in answer.dropped],
        "second_look": asdict(answer.second_look) if answer.second_look else None,
        "seconds": answer.seconds, "stats": asdict(answer.stats) if answer.stats else None}


def _passage(source: Source) -> dict:
    return {"number": source.number, "name": source.name, "report_id": source.hit.report_id, "page": source.hit.page,
            "score": source.hit.score, "text": source.hit.text}


def _write(file: Path, content: dict | list) -> None:
    """Replace the file in one step, so that a crash can't leave half of it."""
    new = file.with_suffix(".new")
    try:
        new.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
        new.replace(file)
    except BaseException:
        new.unlink(missing_ok=True)
        raise
