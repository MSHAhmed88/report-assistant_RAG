"""Turns answers, passages and traces into HTML for the page.

Reports come from anywhere, so everything that isn't written in this file goes through safe() before it is shown.
"""
import html
import re
import textwrap

from rag.answer import CITATION, CLOSE_ENOUGH, Answer, Source
from rag.app import STOPPED, View
from rag.keywords import Hit, Report
from rag.second_look import SURE_ENOUGH, SecondLook

PREVIEW = 300  # characters of a long passage


def safe(text: object) -> str:
    """Text that a browser shows as it is. $ and { are included because Gradio reads ${...} and {{...}} as commands."""
    return html.escape(str(text)).replace("$", "&#36;").replace("{", "&#123;")


def notice(text: str) -> str:
    if text == STOPPED:  # what the user asked for, not a problem
        return f'<p class="quiet">{STOPPED}</p>'
    return f'<p class="notice" role="alert">{safe(text)}</p>' if text else ""


def message(text: str) -> str:
    """Such as "Added Acme 2025", or the status. An empty line starts a new paragraph."""
    return "".join(f"<p>{safe(part)}</p>" for part in text.split("\n\n") if part)


def answer(view: View, question: str) -> str:
    """The question, the answer as far as it has come, and the pages it cites."""
    names = " and ".join(_name(report) for report in view.searched)
    parts = [f"<h2>{safe(question)}</h2>",
             f'<p class="quiet">{"Searching" if view.busy and not view.sources else "Searched"} {safe(names)}</p>']
    done = view.answer
    if view.text:
        sources = done.sources if done else view.sources
        parts.append('<div class="answer">' + "".join(f"<p>{_with_links(line, sources)}</p>" for line in view.text.splitlines() if line.strip()) + "</div>")
    elif view.busy and view.sources:
        passages = "1 passage" if len(view.sources) == 1 else f"{len(view.sources)} passages"
        usual = "30 to 45 seconds" if len(view.searched) == 2 else "20 to 35 seconds"
        longer = " It may first finish reading the question you stopped, which can add 25 seconds." if view.after_stop else ""
        parts.append(f'<p class="reading">Qwen is reading {passages}. Its first words usually take {usual}.{longer}</p>')
    if done:
        parts += [f'<p class="warning">{safe(warning)}</p>' for warning in _warnings(done, view.searched)]
        cited = [source for source in done.sources if source.number in done.checks.cited]
        if cited and not done.refused_by:
            parts.append('<div class="evidence"><h3>Evidence</h3><ul>' + "".join(
                f"<li>{link(source)} {_place(source.report, source.hit)}</li>" for source in cited) + "</ul></div>")
    return "\n".join(parts)


def passages(sources: list[Source]) -> str:
    if not sources:
        return ""
    return "<h3>Passages found</h3>" + "".join(
        f'<article class="passage"><h4>{link(source)} {_place(source.report, source.hit)}</h4>{_shortened(source.hit.text)}</article>'
        for source in sources)


def trace(view: View) -> str:
    """How the answer was found: who refused, every passage with its score, the second look, and the time each step took."""
    done = view.answer
    if done is None:
        return ""
    names = {report.id: report for report in view.searched}
    used = {source.hit.passage_id: f"Passage {source.number}" for source in done.sources}
    used |= {source.hit.passage_id: "No room" for source in done.dropped}
    parts = [f"<p>{_who_refused(done)}</p>" if done.refused_by else ""]
    if done.found:
        rows = "".join(f"<tr><td>{_place(names[hit.report_id], hit)}</td><td>{hit.score:.2f}</td><td>{used.get(hit.passage_id, 'No')}</td></tr>"
                       for hit in done.found if hit.report_id in names)
        parts.append(f"<table><tr><th>Closest passages</th><th>Score</th><th>Given to Qwen</th></tr>{rows}</table>"
                     f'<p class="quiet">A higher score is a closer match. If every score is below {CLOSE_ENOUGH}, the app refuses without asking Qwen.</p>')
    if done.second_look:
        parts.append(_second_look(done.second_look, shown=done.refused_by is None))
    steps = (("Search", "search"), ("First word", "first_word"), ("Second look", "second_look"), ("Total", "total"))
    parts.append('<ul class="steps">' + "".join(
        f"<li>{name} <b>{done.seconds[key]:.1f} s</b></li>" for name, key in steps if done.seconds.get(key) is not None) + "</ul>")
    return "\n".join(parts)


def link(source: Source) -> str:
    """The passage's number, which opens the PDF at its page in a new tab."""
    return (f'<a class="cite" href="/reports/{source.report.id}.pdf#page={source.hit.page}" target="_blank" rel="noopener" '
            f'title="{safe(source.name)}">{source.number}</a>')


def _name(report: Report) -> str:
    return f"{report.company} {report.year}"


def _place(report: Report, hit: Hit) -> str:
    printed = f" (printed {hit.label})" if hit.label and hit.label != str(hit.page) else ""
    return safe(f"{_name(report)}, page {hit.page}{printed}")


def _with_links(text: str, sources: list[Source]) -> str:
    given = {source.number: source for source in sources}

    def linked(citation: re.Match) -> str:
        # Each number of a passage that Qwen was given, but not the 38 in "[1, page 38]"
        parts = re.split(r"(pages?\s*\d+|\d+)", citation[0], flags=re.IGNORECASE)
        return '<span class="cites">' + "".join(
            link(given[int(part)]) if part.isdecimal() and int(part) in given else safe(part) for part in parts) + "</span>"

    shown, end = [], 0
    for citation in CITATION.finditer(text):
        shown += [safe(text[end:citation.start()]), linked(citation)]
        end = citation.end()
    return "".join([*shown, safe(text[end:])])


def _shortened(text: str) -> str:
    preview = textwrap.shorten(text, PREVIEW, placeholder=" …")
    if len(preview) >= len(" ".join(text.split())):
        return f"<p>{safe(text)}</p>"
    return (f'<details><summary><span class="preview">{safe(preview)}</span> <span class="more">Show all</span>'
            f'<span class="less">Show less</span></summary><p>{safe(text)}</p></details>')


def _warnings(done: Answer, searched: list[Report]) -> list[str]:
    warnings = []
    if done.refused_by == "qwen":
        warnings.append("Qwen found no answer in the passages. It sometimes misses one, so look at the passages below.")
    if done.unfinished:
        warnings.append(done.unfinished)
    if done.checks.figures_not_found:
        warnings.append(f"Check these figures. They aren't in the passages in this form: {', '.join(done.checks.figures_not_found)}")
    if done.dropped:
        numbers = " and ".join(str(source.number) for source in done.dropped)
        warnings.append(f"There was no room for passage {numbers}, so Qwen didn't read it." if len(done.dropped) == 1 else
                        f"There was no room for passages {numbers}, so Qwen didn't read them.")
    if not done.checks.cited and not done.refused_by:
        warnings.append("This answer names no passage, so check it against the ones below.")
    cited = {source.report.id for source in done.sources if source.number in done.checks.cited}
    if len(searched) == 2 and len(cited) == 1 and not done.refused_by and not done.unfinished:
        [used], [missing] = ([_name(report) for report in searched if (report.id in cited) == wanted] for wanted in (True, False))
        there = f" The passages from {missing} are below." if any(_name(source.report) == missing for source in done.sources) else ""
        warnings.append(f"This answer only cites {used}.{there}")
    return warnings


def _who_refused(done: Answer) -> str:
    return {"search": "No passage seemed related to the question, so Qwen wasn't asked.",
            "topic": "The question named no topic to compare, so nothing was searched.",
            "qwen": "Qwen read the passages and found no answer in them."}[done.refused_by]


def _second_look(look: SecondLook, shown: bool) -> str:
    parts = [f"Qwen first refused, so it was asked for the closest sentence. It wrote: “{safe(look.copied.strip())}”"]
    if look.problem:
        parts.append(f"It ended early: {safe(look.problem)}")
    elif look.chance is None:
        parts.append("That isn't a sentence in the passages, so the refusal stood.")
    else:
        parts.append(f"The report's sentence is “{safe(look.judged)}”. Qwen rated it {look.chance:.0%} likely to answer the question. "
                     f"It needed {SURE_ENOUGH:.0%}, so {'it was shown' if shown else 'the refusal stood'}.")
    return "".join(f"<p>{part}</p>" for part in parts)
