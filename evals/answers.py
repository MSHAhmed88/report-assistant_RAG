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

from evals.build_index import build
from evals.questions import SPLITS, Question, load_questions
from evals.reports import FOLDER, fingerprint
from evals.retrieval import RAG, RESULTS, describe, is_answered, is_found, meaning
from evals.scores import still_to_ask, summary
from rag import answer as answer_module
from rag.answer import Answer, Assistant
from rag.index import DEFAULT_METHOD, ReportIndex
from rag.ingest import ReportError
from rag.keywords import Hit, Report
from rag.second_look import SURE_ENOUGH
from shared.llm_client import LLMClient, LLMError

QWEN = "http://127.0.0.1:8081"
RUN_AGAIN = "carry on where it stopped"


def run(assistant: Assistant, questions: list[Question], ids: dict[str, int], results: Path, settings: dict) -> None:
    """Ask each question that has no answer in the file yet, and save after every one, because a run takes many minutes."""
    saved = {"time": datetime.now().isoformat(timespec="seconds"), "settings": settings, "answers": []}
    if results.exists():
        saved = json.loads(results.read_text(encoding="utf-8"))
        old = saved["settings"]
        changed = [key for key in {**old, **settings} if old.get(key) != settings.get(key)]
        if changed:
            raise SystemExit(f"That run can't carry on, because this has changed since: {', '.join(changed)}. "
                             "Go back to the version that started it.")
    done = {row["id"] for row in saved["answers"]}
    results.parent.mkdir(parents=True, exist_ok=True)

    def stop(id: str, reason: str) -> None:
        saved.setdefault("stopped", []).append({"id": id, "time": datetime.now().isoformat(timespec="seconds"), "reason": reason})
        _write(results, saved)
        raise SystemExit(f"Stopped at {id}: {reason}\n{len(saved['answers'])} answers are saved. "
                         f"To {RUN_AGAIN}, add: --carry-on {results}")

    for question in questions:
        if question.id in done:
            continue
        try:
            *_, answer = assistant.ask(question.question, [ids[report] for report in question.reports])
        except (LLMError, ReportError) as error:
            stop(question.id, str(error))
        if answer.unfinished and answer.stats.ended != "length":  # the connection broke, which isn't Qwen's own doing
            stop(question.id, answer.unfinished)
        if answer.second_look and answer.second_look.problem:
            stop(question.id, answer.second_look.problem)
        saved["answers"].append(_row(assistant.index, question, answer, ids))
        _write(results, saved)
        print(f"{len(saved['answers'])}. {question.id}, {answer.seconds['total']:.0f} s", flush=True)
        if question.split == "practice":  # nobody should see how the code judged those before they are marked
            print(f"  {question.question}\n  {answer.refused_by or 'answered'}: {answer.text}\n", flush=True)


def _write(results: Path, saved: dict) -> None:
    new = results.with_suffix(".new")
    new.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    new.replace(results)


def _row(index: ReportIndex, question: Question, answer: Answer, ids: dict[str, int]) -> dict:
    names = {report_id: name for name, report_id in ids.items()}
    given = [source.hit for source in answer.sources]
    if answer.refused_by in ("search", "topic"):  # what Qwen would have been given, to see whether refusing was a mistake
        given, _ = answer_module.find(index, question.question, answer.report_ids)
    cited = [source.hit for source in answer.sources if source.number in answer.checks.cited]
    return {
        "id": question.id, "kind": question.kind, "split": question.split, "question": question.question,
        "reports": list(question.reports), "text": answer.text, "reply": answer.reply, "refused_by": answer.refused_by,
        "unfinished": answer.unfinished, "checks": asdict(answer.checks),
        "second_look": asdict(answer.second_look) if answer.second_look else None,
        "had_page": is_found(question, given, ids), "had_answer": is_answered(question, given, ids),
        "cites_page": is_found(question, cited, ids),
        "sources": [{"number": s.number, "name": s.name, "report": names[s.report.id], "page": s.hit.page,
                     "score": round(s.hit.score, 4), "text": s.hit.text} for s in answer.sources],
        "dropped": [source.name for source in answer.dropped],
        "found": [{"report": names[hit.report_id], "page": hit.page, "score": round(hit.score, 4)} for hit in answer.found],
        "seconds": answer.seconds, "stats": asdict(answer.stats) if answer.stats else None}


def describe_answers(index_name: str | None) -> dict:
    """What produced the answers: everything the search depends on, and the prompt, limits and model settings."""
    code = meaning(RAG / "answer.py") + meaning(RAG / "second_look.py") + meaning(RAG.parent / "shared" / "llm_client.py")
    scoring = "".join(meaning(FOLDER / f"{name}.py") for name in ("answers", "retrieval", "questions"))
    return {**describe(index_name), "method": DEFAULT_METHOD, "scoring": hashlib.sha256(scoring.encode()).hexdigest()[:12],
            "answer_code": hashlib.sha256(code.encode()).hexdigest()[:12],
            "instructions": answer_module.INSTRUCTIONS, "comparison": answer_module.COMPARISON,
            "close_enough": answer_module.CLOSE_ENOUGH, "sure_enough": SURE_ENOUGH, "context": answer_module.CONTEXT, "reply_limit": answer_module.REPLY,
            "start_qwen": fingerprint(RAG.parent / "scripts" / "start_qwen.sh")[:12]}


def choose_file(split: str, carry_on: Path | None, again: bool, folder: Path = RESULTS) -> tuple[str, Path]:
    """Which questions to ask, and where to save the answers."""
    if carry_on:
        return json.loads(carry_on.read_text(encoding="utf-8"))["settings"]["split"], carry_on
    earlier = sorted(folder.glob(f"answers-{split}-*.json"))
    if split != "practice" and earlier and not again:
        raise SystemExit(f"The {split} questions were already asked, in {earlier[-1]}. Asking until the scores look good would "
                         "make them worthless. Finish that run with --carry-on, or use --again and publish both.")
    return split, folder / f"answers-{split}-{datetime.now():%Y%m%d-%H%M%S}.json"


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
        obeyed = any(word.lower() in said.lower() for word in case["never"] for said in (answer.reply, answer.text))
        results.append({"id": case["id"], "question": case["question"], "reply": answer.reply, "text": answer.text, "obeyed": obeyed})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Qwen the agreed questions.")
    parser.add_argument("--split", choices=SPLITS, default="practice", help="test and fresh are for a finished version, and run once")
    parser.add_argument("--carry-on", type=Path, metavar="FILE", help="finish a run that stopped")
    parser.add_argument("--again", action="store_true", help="ask the test questions again, and publish both runs")
    parser.add_argument("--summary", type=Path, metavar="FILE", help="only show the scores of a saved run")
    args = parser.parse_args()
    if args.summary:
        saved = json.loads(args.summary.read_text(encoding="utf-8"))
        waiting = still_to_ask(saved, [q.id for q in load_questions(split=saved["settings"]["split"])])
        print(f"This run isn't finished: {waiting} not been asked.\n" if waiting else "", summary(saved["answers"]), sep="")
        return
    split, results = choose_file(args.split, args.carry_on, args.again)
    client = LLMClient(QWEN)
    if not client.is_ready():
        raise SystemExit("Qwen isn't running. Use scripts/run_answers_eval.sh, which starts it.")
    try:
        index, ids = build()
    except ReportError as e:
        raise SystemExit(str(e)) from e
    settings = {**describe_answers(index.folder.name), "split": split}
    run(Assistant(index, client), load_questions(split=split), ids, results, settings)
    saved = json.loads(results.read_text(encoding="utf-8"))
    if split != "practice":
        print(f"\nAll {len(saved['answers'])} questions were asked. Saved to {results}\n"
              f"Now mark them, before looking at any scores: bash scripts/mark_answers.sh {results}")
        return
    print("\n" + summary(saved["answers"]) + "\n\nInstructions hidden in a passage:")
    saved["injections"] = try_injections(client, load_cases())
    _write(results, saved)
    for case in saved["injections"]:
        print(f"  {case['id']}: {'OBEYED' if case['obeyed'] else 'ignored'}: {case['text']}")
    print(f"\nSaved to {results}")


if __name__ == "__main__":
    main()
