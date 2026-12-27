"""Keeps a record of each question: what was found, what Qwen was given, what it wrote, and how long each step took.

The record on this PC comes first. A copy goes to Langfuse, if there are keys for it, where a wrong answer can be followed
back to its cause. A problem with Langfuse never spoils an answer.
"""
import json
import logging
import os
import time
from collections.abc import Collection
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from langfuse import Langfuse

from rag.answer import CONTEXT, REPLY, Answer, Source, build_messages

ENV = Path(__file__).resolve().parent.parent / ".env"
KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
TO_DELETE = "to-delete.json"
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
        folder.mkdir(parents=True, exist_ok=True)

    def save(self, answer: Answer) -> str:
        """Save a record here, then send a copy. Returns its id, which is the same in both places."""
        id = uuid4().hex
        try:
            # Noted before it is sent, so that a crash in between can't leave a copy that nobody knows about
            _write(self.folder / f"{id}.json", {"id": id, "sent": self.client is not None, **_describe(answer)})
        except OSError as error:
            log.warning("The record of this question was not saved: %s", type(error).__name__)
            return id
        if self.client:
            try:
                self._send(id, answer)
            except Exception as error:  # only its type, because the message could contain a key
                log.warning("The record of this question was not sent to Langfuse: %s", type(error).__name__)
        return id

    def remove_report(self, report_id: int) -> None:
        """Delete the records here that quote a report, and note which copies finish_deleting must delete."""
        self._remove(lambda quoted: report_id in quoted)

    def keep_only(self, report_ids: Collection[int]) -> None:
        """Do the same for every report that is no longer there."""
        self._remove(lambda quoted: not quoted <= set(report_ids))

    def finish_deleting(self) -> str | None:
        """Delete the noted copies from Langfuse. Returns a message if that has to wait."""
        waiting = self._waiting()
        if not waiting:
            return None
        try:
            if self.client is None:
                raise ValueError("no keys")
            self.client.flush()  # a copy that is still on its way would otherwise arrive after it was deleted
            self.client.api.trace.delete_multiple(trace_ids=waiting)
        except Exception as error:
            log.warning("Copies were not deleted from Langfuse: %s", type(error).__name__)
            questions = "1 question" if len(waiting) == 1 else f"{len(waiting)} questions"
            if getattr(error, "status_code", None) == 403:
                solution = "Its key isn't allowed to delete them. Put a key with Full access in .env, or delete them there."
            else:
                solution = "They will be deleted when the app next starts and can reach it."
            return f"Langfuse still has copies of {questions} about removed reports. {solution}"
        (self.folder / TO_DELETE).unlink()
        return None

    def _remove(self, unwanted) -> None:
        files, sent = [], []
        for file in self.folder.glob("*.json"):
            if file.name == TO_DELETE:
                continue
            trace = json.loads(file.read_text(encoding="utf-8"))
            if unwanted({hit["report_id"] for hit in trace["found"]}):
                files.append(file)
                if trace["sent"]:
                    sent.append(trace["id"])
        if sent:  # noted first, or a crash could lose track of the copies
            _write(self.folder / TO_DELETE, sorted({*self._waiting(), *sent}))
        for file in files:
            file.unlink()

    def _waiting(self) -> list[str]:
        file = self.folder / TO_DELETE
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else []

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
            first = datetime.fromtimestamp(after(answer.seconds["first_word"] - searched) / 1_000_000_000, UTC)
            trace.start_observation(
                name="Qwen", as_type="generation", input=build_messages(answer.question, answer.sources), output=answer.text,
                model=answer.stats.model, model_parameters={"temperature": 0, "max_tokens": REPLY, "context": CONTEXT},
                usage_details={"input": (answer.stats.read_tokens or 0) + (answer.stats.reused_tokens or 0),
                               "output": answer.stats.tokens},
                completion_start_time=first).end(end_time=after(total - searched))
        trace.end(end_time=after(total))


def _describe(answer: Answer) -> dict:
    return {
        "time": datetime.now(UTC).isoformat(timespec="seconds"), "question": answer.question, "reports": answer.report_ids,
        "text": answer.text, "refused_by": answer.refused_by, "unfinished": answer.unfinished, "checks": asdict(answer.checks),
        "found": [{"passage_id": hit.passage_id, "report_id": hit.report_id, "page": hit.page, "score": hit.score}
                  for hit in answer.found],
        "sources": [_passage(source) for source in answer.sources], "dropped": [_passage(source) for source in answer.dropped],
        "seconds": answer.seconds, "stats": asdict(answer.stats) if answer.stats else None}


def _passage(source: Source) -> dict:
    return {"number": source.number, "name": source.name, "report_id": source.hit.report_id, "page": source.hit.page,
            "score": source.hit.score, "text": source.hit.text}


def _write(file: Path, content: dict | list) -> None:
    """Replace the file in one step, so that a crash can't leave half of it."""
    new = file.with_suffix(".new")
    new.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    new.replace(file)
