"""Ask a question about one of the public reports, or compare two, from the command line.

    bash scripts/ask.sh "How many programmers use Nvidia's software tools?" nvidia-2025

It uses the same index as the tests. Your own reports can be added when the page is built.
"""
import argparse
import textwrap
from typing import TYPE_CHECKING

from evals.reports import WORKSPACE, PublicReport, load_reports

if TYPE_CHECKING:  # these load slowly, so they are left until the question has been checked
    from rag.answer import Answer, Assistant, Source

QWEN = "http://127.0.0.1:8081"
TRACES = WORKSPACE / "traces"
MOST = 2  # one report, or two to compare, because nothing else has been tested
PREVIEW = 300  # characters of each passage


def choose(question: str | None, names: list[str], reports: list[PublicReport]) -> list[PublicReport]:
    """The reports that were asked for. Stops with an explanation if something is wrong."""
    if not question or not question.strip():
        raise SystemExit("Type a question first, in quotation marks.")
    known = {report.id: report for report in reports}
    names = list(dict.fromkeys(names))
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"There is no report called {' or '.join(unknown)}. There are: {', '.join(known)}")
    if not names:
        raise SystemExit("Add a report after the question, such as nvidia-2026. To see them all, use --list")
    if len(names) > MOST:
        raise SystemExit("Choose one report, or two to compare.")
    return [known[name] for name in names]


def show_answer(assistant: "Assistant", question: str, links: dict[int, str]) -> None:
    """Print the passages, then the answer as it is written, then the pages it cites. links are the reports' addresses."""
    from rag.answer import Answer

    pieces = []
    for part in assistant.ask(question, list(links)):
        if isinstance(part, list):
            _show_passages(part)
        elif isinstance(part, Answer):
            _finish(part, "".join(pieces), links)
        else:
            print(part, end="", flush=True)
            pieces.append(part)


def _show_passages(sources: "list[Source]") -> None:
    print("Passages found:\n")
    for source in sources:
        preview = textwrap.shorten(source.hit.text, PREVIEW, placeholder=" …")
        print(f"[{source.number}] {source.name}\n{textwrap.fill(preview, 100, initial_indent='    ', subsequent_indent='    ')}\n")
    print("Qwen is reading them...\n", flush=True)


def _finish(answer: "Answer", shown: str, links: dict[int, str]) -> None:
    if not shown:
        print(answer.text)
    elif shown.strip() == answer.text:
        print()
    else:  # what is already on the screen can't be taken back
        print(f"\n\nThe same answer, with wrong citations removed:\n\n{answer.text}")
    if answer.dropped:
        print(f"\nThere was no room for {', '.join(f'[{source.number}]' for source in answer.dropped)}, so Qwen did not read it.")
    if answer.unfinished:
        print(f"\n{answer.unfinished}")
    if answer.checks.figures_not_found:
        print(f"\nPlease check: not in the passages in this form: {', '.join(answer.checks.figures_not_found)}")
    cited = [source for source in answer.sources if source.number in answer.checks.cited]
    if cited and not answer.refused_by:
        print("\nEvidence:")
        for source in cited:
            print(f"[{source.number}] {source.name}: {links[source.report.id]}#page={source.hit.page}")
    print(f"\nTime taken: {answer.seconds['total']:.0f} s")


def main(words: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scripts/ask.sh", description="Ask a question about one report, or compare two.")
    parser.add_argument("question", nargs="?", help="in quotation marks")
    parser.add_argument("reports", nargs="*", metavar="report", help="such as nvidia-2026; add a second one to compare them")
    parser.add_argument("--list", action="store_true", help="show the reports")
    parser.add_argument("--check", action="store_true", help=argparse.SUPPRESS)  # so that ask.sh doesn't start Qwen for nothing
    args = parser.parse_args(words)
    if args.list:
        print("\n".join(f"{report.id:16} {report.company} {report.year}" for report in load_reports()))
        return
    chosen = choose(args.question, args.reports, load_reports())
    if args.check:
        return

    from evals import build_index
    from rag import traces
    from rag.answer import Assistant
    from rag.ingest import ReportError
    from shared.llm_client import LLMClient, LLMError

    client = LLMClient(QWEN)
    if not client.is_ready():
        raise SystemExit("Qwen isn't running. Use scripts/ask.sh, which starts it.")
    try:
        langfuse = traces.connect()
    except ValueError as error:  # one of its two keys is missing
        print(f"Nothing will be sent to Langfuse: {error}\n")
        langfuse = None
    try:
        index, ids = build_index.build()
        if langfuse:
            print("A copy of this question, its passages and its answer will be sent to Langfuse.\n")
        # The numbers of the reports change when the index is built again, so each index has records of its own
        records = traces.Traces(TRACES / index.folder.name, langfuse)
        show_answer(Assistant(index, client, records), args.question, {ids[report.id]: report.url for report in chosen})
    except (ReportError, LLMError) as error:
        raise SystemExit(f"\n{error}") from error
    finally:
        if langfuse:
            langfuse.flush()  # the copy is sent in the background, and would be lost if the program ended first


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped.") from None
