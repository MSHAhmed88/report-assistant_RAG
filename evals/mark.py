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

from evals.answers import summary
from evals.questions import Question, load_questions
from rag.answer import REFUSAL

KEYS = {"y": "yes", "p": "partly", "n": "no"}
PROMPTS = {
    "supported": "Do the passages it cites support what it says?   y = yes, p = partly, n = no",
    "correct": "Does it correctly answer the question?   y = yes, p = partly, n = no",
    "refusal": "Is this a refusal, which gives no answer?   y = yes, n = no"}


def mark(results: Path, questions: list[Question], ask: Callable[[str], str], show: Callable[..., None] = print) -> None:
    """Ask for each mark that is missing, and save after every one."""
    saved = json.loads(results.read_text(encoding="utf-8"))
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
            _show_agreed(agreed[row["id"]], show)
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
    refusal = []
    if row["refused_by"]:
        if row["refused_by"] != "qwen" or row["text"] == REFUSAL:
            return []
        refusal = ["refusal"]
        if row.get("marks", {}).get("refusal") != "no":
            return refusal
    supported = ["supported"] if row["checks"]["cited"] or row["kind"] == "unanswerable" else []
    return refusal + supported + (["correct"] if row["kind"] != "unanswerable" else [])


def _show_answer(row: dict, place: int, total: int, show: Callable[..., None]) -> None:
    show(f"\n{'=' * 100}\nAnswer {place} of {total}\n\nQuestion: {row['question']}\nReports:  {', '.join(row['reports'])}\n\n"
         f"Qwen's answer:\n{_wrap(row['text'])}\n")
    if row["refused_by"] and row.get("marks", {}).get("refusal") != "no":
        return
    cited = [source for source in row["sources"] if source["number"] in row["checks"]["cited"]]
    if not cited:
        show("It cites nothing, so it counts as not supported.\n")
    for source in cited:
        show(f"Passage [{source['number']}], {source['name']}:\n{_wrap(source['text'])}\n")


def _show_agreed(question: Question, show: Callable[..., None]) -> None:
    show("\nWhere the answer is:")
    for expected in question.expected:
        show(f"  {expected.report}, page {' or '.join(map(str, expected.pages))}: \"{expected.quote}\"")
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
        mark(file, load_questions(), input)
    except (KeyboardInterrupt, EOFError):
        print()
    print("\nYour marks are saved.\n\n" + summary(json.loads(file.read_text(encoding="utf-8"))["answers"]))


if __name__ == "__main__":
    main()
