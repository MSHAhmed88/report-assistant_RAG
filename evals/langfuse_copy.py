"""Copies a saved run to Langfuse, where versions of the search can be compared side by side.

The file saved on this PC stays the record: nothing is searched again, and a run succeeds without Langfuse.
Langfuse's client doesn't say when results are lost on the way, so they are read back before a copy is called done.
What is sent is the questions, the agreed pages and short quotes, and which pages were found, but no passages.

Copy an earlier run with: python -m evals.langfuse_copy evals/results/FILE.json --label "First version"
"""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from langfuse import Evaluation, Langfuse

from evals.questions import Question, load_questions
from evals.reports import FOLDER

DATASET = "report-assistant-v1"
ENV = FOLDER.parent / ".env"
KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
RESULTS = ("found", "answered")
LIMIT = 180  # seconds for a whole copy. It normally takes well under a minute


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


def copy_in_time(results: Path, label: str | None = None, limit: float = LIMIT,
                 command: tuple[str, ...] = (sys.executable, "-m", "evals.langfuse_copy")) -> None:
    """Copy a run in a separate program, which can be stopped. The client can otherwise wait for many minutes."""
    what = [str(results), *(["--label", label] if label else [])]
    try:
        sys.stdout.flush()  # or the scores would appear after the links when the output goes to a file
        subprocess.run([*command, *what], timeout=limit, cwd=FOLDER.parent)
    except subprocess.TimeoutExpired:
        print("Saved here, but Langfuse took too long. Part of the last experiment may be there: delete that experiment, "
              f"then try again with:\n{shlex.join([sys.executable, '-m', 'evals.langfuse_copy', *what])}")


def copy_safely(results: Path, questions: list[Question], label: str | None = None,
                connect: Callable[[], Langfuse | None] = connect) -> bool:
    """Copy a run if there are keys. A problem is explained, but never spoils a run that is already saved."""
    try:
        client = connect()
        if client is None:
            print("Not copied to Langfuse: there are no Langfuse keys in .env.")
            return False
        print("Copying to Langfuse...", flush=True)
        for method, link in copy_run(client, results, questions, label).items():
            print(f"In Langfuse, {method}: {link or 'open the project in Langfuse to see it'}")
        return True
    except Exception as error:
        # Only messages written here are shown, because one from a library could contain a key.
        if getattr(error, "status_code", None) in (401, 403):
            reason = "Langfuse refused the keys. Check both keys and the address in .env"
        else:
            reason = str(error) if type(error) in (ValueError, RuntimeError) else type(error).__name__
        print(f"Saved here, but not copied to Langfuse: {reason}.")
        return False


def copy_run(client: Langfuse, results: Path, questions: list[Question], label: str | None = None,
             wait: float = 45, pause: float = 2) -> dict[str, str | None]:
    """Copy each method of a saved run as one experiment. Returns the link to each, once everything has arrived."""
    saved = json.loads(results.read_text(encoding="utf-8"))
    answers = {}
    for answer in saved["answers"]:
        answers.setdefault(answer["method"], {})[answer["id"]] = answer
    asked = {id for method in answers.values() for id in method}
    unknown = asked - {q.id for q in questions}
    if unknown:
        raise ValueError(f"these questions are no longer in retrieval.toml: {', '.join(sorted(unknown))}")

    if any(result not in row for method in answers.values() for row in method.values() for result in RESULTS):
        raise ValueError("this run was saved before 'found' and 'answered' were both measured, so it can't be compared")

    # Langfuse would add the same results a second time, so the methods already copied are noted beside the file.
    note = results.with_suffix(".langfuse")
    links = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    items = _save_questions(client, [q for q in questions if q.id in asked])
    when = saved["time"].replace("T", " ")
    name = f"{label} ({when})" if label else when
    ending = ", every report searched" if saved["settings"]["all_reports"] else ""
    details = {key: value if isinstance(value, str) else json.dumps(value) for key, value in saved["settings"].items()}
    start = datetime.now(UTC) - timedelta(minutes=5)  # in case the two clocks differ
    for method, rows in answers.items():
        if method in links:
            print(f"{method} is already in Langfuse, so it was not sent again.")
            continue
        experiment = uuid4().hex  # Langfuse would otherwise merge two runs that have the same name
        result = client.run_experiment(
            name=f"Search: {method}", run_name=f"{name}: {method}{ending}",
            description="Results saved on the PC and copied here. The time is in the score called seconds.",
            data=[items[id] for id in rows], task=_replay(rows), evaluators=[_scores(rows)], run_evaluators=[_totals(rows)],
            max_concurrency=1, metadata={**details, "method": method, "results_file": results.name}, experiment_id=experiment)
        deadline = time.monotonic() + wait
        while problem := _missing(client, experiment, rows, start):
            if time.monotonic() > deadline:
                raise RuntimeError(f"{problem} for {method}. Part of it may be there: delete that experiment, then try again")
            time.sleep(pause)
        links[method] = result.experiment_url
        note.write_text(json.dumps(links, indent=1), encoding="utf-8")
    return links


def _missing(client: Langfuse, experiment: str, rows: dict[str, dict], start: datetime) -> str | None:
    """What has not arrived in Langfuse yet, or None if every score is there and is the same as the saved one."""
    try:
        items = _read_all(client.api.experiments.list_items, from_start_time=start, experiment_id=experiment,
                          fields="core,scores")
        totals = _read_all(client.api.scores.get_many, experiment_id=experiment)
    except Exception as error:  # it may be busy, so this is tried again until the time is up
        return f"the copy could not be checked ({type(error).__name__})"
    arrived = {item.experiment_item_id for item in items
               if item.experiment_item_id in rows and _same(item.scores, _scores(rows)(metadata={"id": item.experiment_item_id}))}
    if len(arrived) != len(rows) or len(items) != len(rows):
        return f"{len(arrived)} of {len(rows)} questions arrived"
    wanted = _totals(rows)()
    names = {score.name for score in wanted}
    return None if _same([t for t in totals if t.name in names], wanted) else "the totals didn't arrive"


def _read_all(read: Callable, **what) -> list:
    found, cursor = [], None
    while True:
        page = read(**what, limit=100, cursor=cursor)
        found += page.data
        cursor = page.meta.cursor
        if not cursor:
            return found


def _same(there: list | None, wanted: list) -> bool:
    values = {score.name: score.value for score in there or []}
    return values.keys() == {score.name for score in wanted} and all(
        math.isclose(values[score.name], score.value) for score in wanted)


def _save_questions(client: Langfuse, questions: list[Question]) -> dict:
    """Save new and changed questions under their own ids, so that none is there twice. Returns Langfuse's copies."""
    client.create_dataset(name=DATASET, description="Agreed questions about annual reports, and the pages that answer them")
    there = {item.id: item for item in client.get_dataset(DATASET).items}
    for q in questions:
        expected = [{"report": e.report, "pages": list(e.pages), "quote": e.quote} for e in q.expected]
        content = {"input": {"question": q.question, "reports": list(q.reports)},
                   "expected_output": expected or "The report doesn't say", "metadata": {"id": q.id, "kind": q.kind}}
        old = there.get(q.id)
        if old is None or any(getattr(old, field) != value for field, value in content.items()):
            client.create_dataset_item(dataset_name=DATASET, id=q.id, **content)
    there = {item.id: item for item in client.get_dataset(DATASET).items}
    missing = [q.id for q in questions if q.id not in there]
    if missing:
        raise RuntimeError(f"Langfuse did not keep these questions: {', '.join(missing)}")
    return there


def _replay(rows: dict[str, dict]) -> Callable:
    return lambda *, item, **_: rows[item.id]["hits"]


def _scores(rows: dict[str, dict]) -> Callable:
    def scores(*, metadata, **_):
        row = rows[metadata["id"]]
        return [Evaluation(name=name, value=int(row[name])) for name in RESULTS if row[name] is not None] + [
            Evaluation(name="seconds", value=row["seconds"])]
    return scores


def _totals(rows: dict[str, dict]) -> Callable:
    """The same totals as the table printed on this PC."""
    return lambda **_: [
        Evaluation(name=f"{kind}: {name}", value=sum(row[name] is True for row in rows.values() if row["kind"] == kind))
        for name in RESULTS for kind in ("single", "comparison")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy a saved run to Langfuse.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--label", help="a name for this version of the search; the default is the time it was run")
    args = parser.parse_args()
    if not copy_safely(args.results, load_questions(), args.label):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
