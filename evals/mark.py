"""Shows a person each of Qwen's answers with its passages, and saves whether it is supported and correct.

A computer can't be trusted to judge this, and the person must not be told what a computer thinks.
Stop at any time with q. Run it again to carry on: bash scripts/mark_answers.sh evals/results/FILE.json
"""
import argparse
import json
import random
import textwrap
from collections.abc import Callable
from pathlib import Path

from evals.questions import Question, load_questions
from evals.reports import load_reports
from evals.scores import is_marked, is_refusal_in_doubt, still_to_ask, summary

KEYS = {"y": "yes", "p": "partly", "n": "no"}
PROMPTS = {
    "supported": "Do the passages it cites support what it says?   y = yes, p = partly, n = no",
    "correct": "Does it correctly answer the question?   y = yes, p = partly, n = no",
    "refusal": "Does it leave the question unanswered, and say so?   y = yes, n = no"}


def mark(results: Path, questions: list[Question], ask: Callable[[str], str], show: Callable[..., None] = print,
         links: dict[str, str] | None = None) -> None:
    """Ask for each mark that is missing, and save after every one. links are the addresses of the reports."""
    saved = json.loads(results.read_text(encoding="utf-8"))
    split = saved["settings"].get("split")
    waiting = still_to_ask(saved, [question.id for question in questions if question.split == split])
    if waiting:
        raise SystemExit(f"This run isn't finished: {waiting} not been asked. Marks and answers would overwrite each other.")
    agreed = {question.id: question for question in questions}
    rows = [row for row in saved["answers"] if _marks_needed(row)]
    random.Random(saved["time"]).shuffle(rows)  # mixed, so that a run of similar questions doesn't sway the marks

    def steps() -> list[tuple[int, dict, str]]:
        return [(place, row, name) for place, row in enumerate(rows, start=1) for name in _marks_needed(row)]

    at = next((n for n, (_, row, name) in enumerate(steps()) if name not in row.get("marks", {})), len(steps()))
    shown = None
    while at < len(steps()):
        place, row, name = steps()[at]
        if shown != row["id"]:
            _show_answer(row, place, len(rows), show)
            shown = row["id"]
        if name == "correct":
            _show_agreed(agreed[row["id"]], show, links or {})
        key = ask(f"{PROMPTS[name]}   (b = back, q = stop) ").strip().lower()
        if key == "q":
            return
        if key == "b":
            at, shown = max(at - 1, 0), None
            continue
        if key not in KEYS or (name == "refusal" and key == "p"):
            show("Please type one of the letters.")
            continue
        marks = row.setdefault("marks", {})
        marks[name] = KEYS[key]
        if marks.get("refusal") != "yes" and not row["checks"]["cited"]:
            marks["supported"] = "no"
        if name == "refusal":
            shown = None  # its passages are needed if it turns out to be an answer
        _save(results, saved)
        at += 1


def _marks_needed(row: dict) -> list[str]:
    if row["unfinished"]:
        return []
    refusal = ["refusal"] if is_refusal_in_doubt(row) else []
    if (refusal or row["refused_by"]) and row.get("marks", {}).get("refusal") != "no":
        return refusal
    supported = ["supported"] if row["checks"]["cited"] or row["kind"] == "unanswerable" else []
    return refusal + supported + (["correct"] if row["kind"] != "unanswerable" else [])


def _show_answer(row: dict, place: int, total: int, show: Callable[..., None]) -> None:
    show(f"\n{'=' * 100}\nAnswer {place} of {total}\n\nQuestion: {row['question']}\nReports:  {', '.join(row['reports'])}\n\n"
         f"Qwen's answer:\n{_wrap(row['text'])}\n")
    if is_refusal_in_doubt(row) and row.get("marks", {}).get("refusal") != "no":
        return
    cited = [source for source in row["sources"] if source["number"] in row["checks"]["cited"]]
    if not cited:
        show("It cites nothing, so it counts as not supported.\n")
    for source in cited:
        show(f"Passage [{source['number']}], {source['name']}:\n{_wrap(source['text'])}\n")


def _show_agreed(question: Question, show: Callable[..., None], links: dict[str, str]) -> None:
    show("\nWhere the answer is. The quote only marks the place, so open the page if you are in doubt:")
    for expected in question.expected:
        show(f"  {expected.report}, page {' or '.join(map(str, expected.pages))}: \"{expected.quote}\"")
        if expected.report in links:
            show(f"  {links[expected.report]}#page={expected.pages[0]}")
    show()


def _wrap(text: str) -> str:
    return textwrap.fill(" ".join(text.split()), 100, initial_indent="  ", subsequent_indent="  ")


def _save(results: Path, saved: dict) -> None:
    new = results.with_suffix(".new")
    new.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    new.replace(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mark Qwen's answers.")
    parser.add_argument("results", type=Path)
    file = parser.parse_args().results
    try:
        mark(file, load_questions(), input, links={report.id: report.url for report in load_reports()})
    except (KeyboardInterrupt, EOFError):
        print()
    answers = json.loads(file.read_text(encoding="utf-8"))["answers"]
    rows = [row for row in answers if _marks_needed(row)]
    done = sum(is_marked(row) for row in rows)
    print(f"\nYour marks are saved. {done} of {len(rows)} answers are fully marked.")
    if done == len(rows):  # the scores could sway the marks, so they are not shown before
        print("\n" + summary(answers))
    else:
        print("Run the same command to carry on.")


if __name__ == "__main__":
    main()
