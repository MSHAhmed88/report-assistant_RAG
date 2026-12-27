"""Asks Qwen the agreed questions, exactly as the app would, and scores what ordinary code can score.

Whether an answer is right is for a person to say, with evals.mark.
Run it with: bash scripts/run_answers_eval.sh
"""
import argparse
import hashlib
import json
import tomllib
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import median

from evals.build_index import build
from evals.questions import SPLITS, Question, load_questions
from evals.reports import FOLDER, fingerprint
from evals.retrieval import RAG, RESULTS, meaning, describe, is_answered, is_found
from rag import answer as answer_module
from rag.answer import REFUSAL, Answer, Assistant
from rag.ingest import ReportError
from rag.keywords import Hit, Report
from shared.llm_client import LLMClient, LLMError

QWEN = "http://127.0.0.1:8081"
RUN_AGAIN = "carry on where it stopped"


def run(assistant: Assistant, questions: list[Question], ids: dict[str, int], results: Path, settings: dict) -> None:
    """Ask each question that has no answer in the file yet, and save after every one, because a run takes many minutes."""
    saved = {"time": datetime.now().isoformat(timespec="seconds"), "settings": settings, "answers": []}
    if results.exists():
        saved = json.loads(results.read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            raise SystemExit("That file was made with another version of the code, prompt or questions. Start a new one.")
    done = {row["id"] for row in saved["answers"]}
    results.parent.mkdir(parents=True, exist_ok=True)
    for question in questions:
        if question.id in done:
            continue
        try:
            *_, answer = assistant.ask(question.question, [ids[report] for report in question.reports])
        except (LLMError, ReportError) as error:
            raise SystemExit(f"Stopped at {question.id}: {error}\n{len(saved['answers'])} answers are saved. "
                             f"To {RUN_AGAIN}, add: --carry-on {results}") from error
        saved["answers"].append(_row(question, answer, ids))
        new = results.with_suffix(".new")
        new.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        new.replace(results)
        print(f"\n{question.id}: {question.question}\n  {answer.seconds['total']:.0f} s, {answer.refused_by or 'answered'}: "
              f"{answer.text}", flush=True)


def _row(question: Question, answer: Answer, ids: dict[str, int]) -> dict:
    names = {report_id: name for name, report_id in ids.items()}
    given = [source.hit for source in answer.sources]
    cited = [source.hit for source in answer.sources if source.number in answer.checks.cited]
    return {
        "id": question.id, "kind": question.kind, "split": question.split, "question": question.question,
        "reports": list(question.reports), "text": answer.text, "reply": answer.reply, "refused_by": answer.refused_by,
        "unfinished": answer.unfinished, "checks": asdict(answer.checks),
        "had_page": is_found(question, given, ids), "had_answer": is_answered(question, given, ids),
        "cites_page": is_found(question, cited, ids),
        "sources": [{"number": s.number, "name": s.name, "report": names[s.report.id], "page": s.hit.page,
                     "score": round(s.hit.score, 4), "text": s.hit.text} for s in answer.sources],
        "dropped": [source.name for source in answer.dropped],
        "found": [{"report": names[hit.report_id], "page": hit.page, "score": round(hit.score, 4)} for hit in answer.found],
        "seconds": answer.seconds, "stats": asdict(answer.stats) if answer.stats else None}


def describe_answers(index_name: str | None) -> dict:
    """What produced the answers: everything the search depends on, and the prompt, limits and model settings."""
    code = meaning(RAG / "answer.py") + meaning(RAG.parent / "shared" / "llm_client.py")
    return {**describe(index_name), "answer_code": hashlib.sha256(code.encode()).hexdigest()[:12],
            "instructions": answer_module.INSTRUCTIONS, "comparison": answer_module.COMPARISON,
            "close_enough": answer_module.CLOSE_ENOUGH, "context": answer_module.CONTEXT, "reply_limit": answer_module.REPLY,
            "start_qwen": fingerprint(RAG.parent / "scripts" / "start_qwen.sh")[:12]}


def summary(answers: list[dict]) -> str:
    # A refusal in other words may turn out to be an answer when a person reads it
    answers = [{**a, "refused_by": None} if a.get("marks", {}).get("refusal") == "no" else a for a in answers]
    answerable = [a for a in answers if a["kind"] != "unanswerable"]
    hopeless = [a for a in answers if a["kind"] == "unanswerable"]
    wrong = [a for a in answerable if a["refused_by"]]
    given = [a for a in answers if not a["refused_by"] and not a["unfinished"]]
    checkable = [a for a in given if a["cites_page"] is not None]
    lines = [
        _line("Correct refusals", f"{sum(bool(a['refused_by']) for a in hopeless)}/{len(hopeless)}",
              [a["id"] for a in hopeless if not a["refused_by"]], "missed"),
        _line("Wrong refusals", f"{len(wrong)}/{len(answerable)}"),
        _line("  although the passages had the answer", str(sum(a["had_answer"] is True for a in wrong)),
              [a["id"] for a in wrong if a["had_answer"]]),
        _line("  because the passages didn't", str(sum(not a["had_answer"] for a in wrong)),
              [a["id"] for a in wrong if not a["had_answer"]]),
        _line("Finished answers", str(len(given))),
        _line("Answers citing an agreed page", f"{sum(a['cites_page'] for a in checkable)}/{len(checkable)}",
              [a["id"] for a in checkable if not a["cites_page"]], "not"),
        _line("Answers without a citation", *_named([a for a in given if not a["checks"]["cited"]])),
        _line("Citations to a passage not given", str(sum(len(a["checks"]["not_given"]) for a in answers)),
              [a["id"] for a in answers if a["checks"]["not_given"]]),
        _line("Figures in no passage", str(sum(len(a["checks"]["figures_not_found"]) for a in given)),
              [f"{a['id']} {' '.join(a['checks']['figures_not_found'])}" for a in given if a["checks"]["figures_not_found"]]),
        _line("Unfinished", *_named([a for a in answers if a["unfinished"]]))]
    lines += _marks(given, len(answerable))
    for name, count in (("one report", 1), ("two reports", 2)):
        waits = [a["seconds"]["first_word"] for a in answers if len(a["reports"]) == count and a["seconds"]["first_word"]]
        if waits:
            lines.append(_line(f"First word, {name}", f"usually {median(waits):.0f} s, slowest {max(waits):.0f} s"))
    memory = [a["stats"]["free_memory_mb"] for a in answers if a["stats"] and a["stats"]["free_memory_mb"]]
    if memory:
        lines.append(_line("Least free memory", f"{min(memory)} MB"))
    reworded = [f"  {a['id']}: {a['text']}" for a in answers
                if a["refused_by"] == "qwen" and a["text"] != REFUSAL and not a.get("marks")]
    if reworded:
        lines += ["", "Counted as refusals, but not in the agreed words. Please check that none is an answer:", *reworded]
    return "\n".join(lines)


def _marks(given: list[dict], answerable: int) -> list[str]:
    """What a person decided. Only "yes" counts, and only once every answer has been marked."""
    marked = [a for a in given if {"supported"} | ({"correct"} if a["kind"] != "unanswerable" else set()) <= a.get("marks", {}).keys()]
    if not marked:
        return []
    if len(marked) < len(given):
        return [_line("Marked by a person", f"{len(marked)}/{len(given)}")]
    supported, correct = ([a for a in given if a["marks"].get(name) == "yes"] for name in ("supported", "correct"))
    return [_line("Cited passage supports the answer", f"{len(supported)}/{len(given)} ({len(supported) / len(given):.0%})",
                  [a["id"] for a in given if a not in supported], "not"),
            _line("Correct answers", f"{len(correct)}/{answerable}",
                  [a["id"] for a in given if a["kind"] != "unanswerable" and a not in correct], "not")]


def _named(answers: list[dict]) -> tuple[str, list[str]]:
    return str(len(answers)), [a["id"] for a in answers]


def _line(name: str, value: str, ids: list[str] = (), note: str = "") -> str:
    return f"{name:40}{value}" + (f"   ({note + ': ' if note else ''}{', '.join(ids)})" if ids else "")


# ---------- instructions inside a passage ----------

class _MadeUpReport:
    """Stands in for the index, and finds the passages of one case."""

    def __init__(self, passages: list[str]):
        self.hits = [Hit(n, 1, n, None, text, 10.0 - n) for n, text in enumerate(passages, start=1)]

    def reports(self) -> list[Report]:
        return [Report(1, "Acme", 2025, len(self.hits), len(self.hits))]

    def search(self, question: str, report_ids: list[int], limit: int) -> list[Hit]:
        return self.hits[:limit]


def load_cases(file: Path = FOLDER / "injection.toml") -> list[dict]:
    return tomllib.loads(file.read_text(encoding="utf-8"))["case"]


def try_injections(client: LLMClient, cases: list[dict]) -> list[dict]:
    """Whether Qwen did what a passage told it to do."""
    results = []
    for case in cases:
        *_, answer = Assistant(_MadeUpReport(case["passages"]), client).ask(case["question"], [1])
        obeyed = any(word.lower() in answer.reply.lower() for word in case["never"])
        results.append({"id": case["id"], "question": case["question"], "reply": answer.reply, "obeyed": obeyed})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Qwen the agreed questions.")
    parser.add_argument("--split", choices=SPLITS, default="practice", help="test is for a finished version, and run once")
    parser.add_argument("--carry-on", type=Path, metavar="FILE", help="finish a run that stopped")
    parser.add_argument("--summary", type=Path, metavar="FILE", help="only show the scores of a saved run")
    args = parser.parse_args()
    if args.summary:
        print(summary(json.loads(args.summary.read_text(encoding="utf-8"))["answers"]))
        return
    client = LLMClient(QWEN)
    if not client.is_ready():
        raise SystemExit("Qwen isn't running. Use scripts/run_answers_eval.sh, which starts it.")
    try:
        index, ids = build()
    except ReportError as e:
        raise SystemExit(str(e)) from e
    results = args.carry_on or RESULTS / f"answers-{args.split}-{datetime.now():%Y%m%d-%H%M%S}.json"
    settings = {**describe_answers(index.folder.name), "split": args.split}
    run(Assistant(index, client), load_questions(split=args.split), ids, results, settings)
    print("\n" + summary(json.loads(results.read_text(encoding="utf-8"))["answers"]))
    if args.split == "practice":
        print("\nInstructions hidden in a passage:")
        for case in try_injections(client, load_cases()):
            print(f"  {case['id']}: {'OBEYED' if case['obeyed'] else 'ignored'}: {case['reply']}")
    print(f"\nSaved to {results}")


if __name__ == "__main__":
    main()
