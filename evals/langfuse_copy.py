"""Copies a saved run of the search or of the answers to Langfuse, where versions can be compared side by side.

The file saved on this PC stays the record: nothing is searched again, and a run succeeds without Langfuse.
Langfuse's client doesn't say when results are lost on the way, so they are read back before a copy is called done.
What is sent is the questions, the agreed pages and short quotes, and which pages were found. A run of answers also sends
what Qwen wrote, the passages it was given, and the marks a person gave.

Copy an earlier run with: python -m evals.langfuse_copy evals/results/FILE.json --label "First version"
"""
import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from langfuse import Evaluation, Langfuse

from evals.questions import Question, load_questions
from evals.reports import FOLDER
from evals.scores import is_marked, still_to_ask, was_answered, was_refused
from rag.traces import connect

DATASET = "report-assistant-v1"
RESULTS = ("found", "answered")
LIMIT = 180  # seconds for a whole copy. It normally takes well under a minute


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
    replies = any("reply" in answer for answer in saved["answers"])
    waiting = replies and still_to_ask(saved, [q.id for q in questions if q.split == saved["settings"].get("split")])
    if waiting:
        raise ValueError(f"the run isn't finished: {waiting} not been asked")
    answers = _one_group(saved["answers"]) if replies else {}
    for answer in saved["answers"] if not replies else []:
        answers.setdefault(answer["method"], {})[answer["id"]] = answer
    asked = {id for method in answers.values() for id in method}
    unknown = asked - {q.id for q in questions}
    if unknown:
        raise ValueError(f"these questions are no longer in retrieval.toml: {', '.join(sorted(unknown))}")

    if not replies and any(result not in row for method in answers.values() for row in method.values() for result in RESULTS):
        raise ValueError("this run was saved before 'found' and 'answered' were both measured, so it can't be compared")

    # Langfuse would add the same results a second time, so the methods already copied are noted beside the file.
    note = results.with_suffix(".langfuse")
    links = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    items = _save_questions(client, [q for q in questions if q.id in asked])
    when = saved["time"].replace("T", " ")
    name = f"{label} ({when})" if label else when
    ending = ", every report searched" if saved["settings"].get("all_reports") else ""
    details = {key: value if isinstance(value, str) else json.dumps(value) for key, value in saved["settings"].items()}
    details = {key: value for key, value in details.items() if len(value) <= 200}  # Langfuse drops longer ones
    start = datetime.now(UTC) - timedelta(minutes=5)  # in case the two clocks differ
    for method, rows in answers.items():
        if method in links:
            print(f"{method} is already in Langfuse, so it was not sent again.")
            if links.get(f"{method}: marks", _marks_of(rows)) != _marks_of(rows):
                print(f"Its marks have changed since. To send them, delete that experiment in Langfuse and {note}, then copy again.")
            continue
        experiment = uuid4().hex  # Langfuse would otherwise merge two runs that have the same name
        result = client.run_experiment(
            name="Answers" if replies else f"Search: {method}", run_name=f"{name}: {method}{ending}",
            description="Results saved on the PC and copied here. The time is in the score called seconds.",
            data=[items[id] for id in rows], task=_replay(rows), evaluators=[_scores(rows)], run_evaluators=[_totals(rows)],
            max_concurrency=1, metadata={**details, "method": method, "results_file": results.name}, experiment_id=experiment)
        deadline = time.monotonic() + wait
        while problem := _missing(client, experiment, rows, start):
            if time.monotonic() > deadline:
                raise RuntimeError(f"{problem} for {method}. Part of it may be there: delete that experiment, then try again")
            time.sleep(pause)
        links[method] = result.experiment_url
        if replies:
            links[f"{method}: marks"] = _marks_of(rows)
        note.write_text(json.dumps(links, indent=1), encoding="utf-8")
    return {method: links[method] for method in links if method in answers or not method.endswith(": marks")}


def _marks_of(rows: dict[str, dict]) -> str:
    return hashlib.sha256(json.dumps({id: row.get("marks") for id, row in rows.items()}, sort_keys=True).encode()).hexdigest()[:12]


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


def _one_group(answers: list[dict]) -> dict[str, dict]:
    """Marks added after a copy make a second experiment, because Langfuse can't change the first."""
    marked = any(answer.get("marks") for answer in answers)
    if marked and not all(is_marked(answer) for answer in answers):
        raise ValueError("some answers have no marks yet. Finish marking first")
    return {"marked answers" if marked else "answers": {answer["id"]: answer for answer in answers}}


def _replay(rows: dict[str, dict]) -> Callable:
    def replay(*, item, **_):
        row = rows[item.id]
        if "reply" not in row:
            return row["hits"]
        return {"answer": row["text"], "qwen_wrote": row["reply"],
                "passages": [f"[{s['number']}] {s['name']}: {s['text']}" for s in row["sources"]],
                **({"second_look": row["second_look"]} if row.get("second_look") else {})}
    return replay


def _answer_scores(row: dict) -> dict[str, float]:
    """Yes is 1 and no is 0. A mark of "partly" is 0, because only a full yes counts."""
    scores = {"correct refusal" if row["kind"] == "unanswerable" else "wrong refusal": int(was_refused(row))}
    if was_answered(row):
        if row["cites_page"] is not None:
            scores["cites an agreed page"] = int(row["cites_page"])
        scores["figures not found"] = len(row["checks"]["figures_not_found"])
        for name, mark in (("passage supports it", "supported"), ("correct", "correct")):
            if mark in row.get("marks", {}):
                scores[name] = int(row["marks"][mark] == "yes")
    scores["citations not given"] = len(row["checks"]["not_given"])
    if row["seconds"]["first_word"]:
        scores["first word (s)"] = row["seconds"]["first_word"]
    return {**scores, "seconds": row["seconds"]["total"]}


def _answer_totals(rows: dict[str, dict]) -> dict[str, float]:
    scores = [_answer_scores(row) for row in rows.values()]
    totals = {"correct refusals": "correct refusal", "wrong refusals": "wrong refusal", "citations not given": "citations not given"}
    if any(row.get("marks") for row in rows.values()):
        totals |= {"passage supports it": "passage supports it", "correct": "correct"}
    return {total: sum(score.get(name, 0) for score in scores) for total, name in totals.items()}


def _scores(rows: dict[str, dict]) -> Callable:
    def scores(*, metadata, **_):
        row = rows[metadata["id"]]
        if "reply" in row:
            return [Evaluation(name=name, value=value) for name, value in _answer_scores(row).items()]
        return [Evaluation(name=name, value=int(row[name])) for name in RESULTS if row[name] is not None] + [
            Evaluation(name="seconds", value=row["seconds"])]
    return scores


def _totals(rows: dict[str, dict]) -> Callable:
    """The same totals as the table printed on this PC."""
    if any("reply" in row for row in rows.values()):
        return lambda **_: [Evaluation(name=name, value=value) for name, value in _answer_totals(rows).items()]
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
