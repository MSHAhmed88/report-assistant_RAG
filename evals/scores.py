"""What can be said about a saved run of answers: the scores that code can work out, and the marks a person gave."""
from statistics import median

from rag.answer import NOT_SAID, REFUSAL


def is_refusal_in_doubt(answer: dict) -> bool:
    """Whether a person must say if this is a refusal, because code can't be sure to recognise every wording.

    That is any reply in other words, any that also says something else, any without a citation, and any reply to a
    question that the reports can't answer.
    """
    if answer["unfinished"]:
        return False
    if answer["refused_by"]:
        return answer["refused_by"] == "qwen" and answer["text"] != REFUSAL
    return (answer["kind"] == "unanswerable" or not answer["checks"]["cited"]
            or bool(NOT_SAID.search(answer["text"].replace("’", "'"))))


def was_refused(answer: dict) -> bool:
    """A person decides if there is any doubt. Until then, what the code thought is used."""
    mark = answer.get("marks", {}).get("refusal")
    return mark == "yes" if mark else bool(answer["refused_by"])


def was_answered(answer: dict) -> bool:
    return not was_refused(answer) and not answer["unfinished"]


def is_marked(answer: dict) -> bool:
    """Whether a person has given every mark that this answer needs."""
    if is_refusal_in_doubt(answer) and "refusal" not in answer.get("marks", {}):
        return False
    if not was_answered(answer):
        return True
    return {"supported"} | ({"correct"} if answer["kind"] != "unanswerable" else set()) <= answer.get("marks", {}).keys()


def still_to_ask(saved: dict, ids: list[str]) -> str | None:
    """How many questions a run has not reached yet, in words. Until then it must not be marked or copied."""
    missing = len(set(ids) - {answer["id"] for answer in saved["answers"]})
    return None if not missing else "1 question has" if missing == 1 else f"{missing} questions have"


def summary(answers: list[dict]) -> str:
    answerable = [a for a in answers if a["kind"] != "unanswerable"]
    hopeless = [a for a in answers if a["kind"] == "unanswerable"]
    wrong = [a for a in answerable if was_refused(a)]
    given = [a for a in answers if was_answered(a)]
    checkable = [a for a in given if a["cites_page"] is not None]
    lines = [
        _line("Correct refusals", f"{sum(was_refused(a) for a in hopeless)}/{len(hopeless)}",
              [a["id"] for a in hopeless if not was_refused(a)], "missed"),
        _line("Wrong refusals", f"{len(wrong)}/{len(answerable)}"),
        _line("  although the passages had the answer", str(sum(a["had_answer"] is True for a in wrong)),
              [a["id"] for a in wrong if a["had_answer"]]),
        _line("  because the passages didn't", str(sum(not a["had_answer"] for a in wrong)),
              [a["id"] for a in wrong if not a["had_answer"]]),
        _line("  by code, before Qwen was asked", *_named([a for a in wrong if a["refused_by"] in ("search", "topic")])),
        _line("Finished answers", str(len(given))),
        # These quote the report, so the passage always supports them. Whether they are correct is another matter
        _line("Answers from the second look", *_named([a for a in given if a.get("second_look") and not a["refused_by"]])),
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
            lines.append(_line(f"First word, {name}", f"usually {median(waits):.1f} s, slowest {max(waits):.1f} s"))
    memory = [a["stats"]["free_memory_mb"] for a in answers if a["stats"] and a["stats"]["free_memory_mb"]]
    if memory:
        lines.append(_line("Least free memory", f"{min(memory)} MB"))
    reworded = [f"  {a['id']}: {a['text']}" for a in answers
                if is_refusal_in_doubt(a) and "refusal" not in a.get("marks", {})]
    if reworded:
        lines += ["", "A person should decide whether these are refusals:", *reworded]
    return "\n".join(lines)


def _marks(given: list[dict], answerable: int) -> list[str]:
    """What a person decided. Only "yes" counts, and only once every answer has been marked."""
    marked = [a for a in given if is_marked(a)]
    if not marked:
        return []
    if len(marked) < len(given):
        return [_line("Marked by a person", f"{len(marked)}/{len(given)}")]
    supported, correct = ([a for a in given if a["marks"].get(name) == "yes"] for name in ("supported", "correct"))
    return [_line("Cited passage supports the answer", f"{len(supported)}/{len(given)} ({len(supported) / len(given):.1%})",
                  [a["id"] for a in given if a not in supported], "not"),
            _line("Correct answers", f"{len(correct)}/{answerable}",
                  [a["id"] for a in given if a["kind"] != "unanswerable" and a not in correct], "not")]


def _named(answers: list[dict]) -> tuple[str, list[str]]:
    return str(len(answers)), [a["id"] for a in answers]


def _line(name: str, value: str, ids: list[str] = (), note: str = "") -> str:
    return f"{name:40}{value}" + (f"   ({note + ': ' if note else ''}{', '.join(ids)})" if ids else "")
