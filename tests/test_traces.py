import json
import logging
from types import SimpleNamespace

import pytest

from rag.answer import REFUSAL, Answer, Assistant, Checks, Source
from rag.index import ReportIndex
from rag.keywords import Hit, Report
from rag.traces import Traces
from shared.llm_client import LLMClient
from shared.performance import ReplyStats
from tests.fake_embedder import FakeEmbedder
from tests.fake_qwen import FakeQwen
from tests.fake_reranker import FakeReranker
from tests.pdfs import make_pdf

ACME, OTHER = Report(1, "Acme", 2025, 90, 300), Report(2, "Other", 2024, 80, 200)
SECOND = 1_000_000_000  # Langfuse wants times in nanoseconds


class FakeStep:
    def __init__(self, client, what):
        self.client, self.what, self.steps, self.ended = client, what, [], None

    def start_observation(self, **what):
        self.steps.append(FakeStep(self.client, what))
        return self.steps[-1]

    def end(self, *, end_time):
        self.ended = end_time


class FakeLangfuse:
    """Keeps what it is sent. broken is raised by every call, as when there is no internet."""

    def __init__(self, folder=None, broken=None):
        self.traces, self.deleted, self.broken, self.folder, self.saved_first = [], [], broken, folder, []
        self.api = SimpleNamespace(trace=SimpleNamespace(delete_multiple=self._delete))

    def start_observation(self, *, trace_context, **what):
        if self.folder:
            self.saved_first.append((self.folder / f"{trace_context['trace_id']}.json").exists())
        if self.broken:
            raise self.broken
        self.traces.append(FakeStep(self, {**what, "id": trace_context["trace_id"]}))
        return self.traces[-1]

    def flush(self):
        pass

    def _delete(self, *, trace_ids):
        if self.broken:
            raise self.broken
        self.deleted += trace_ids


def answer(*reports, refused_by=None, text="Debt fell [1]."):
    hits = [Hit(10 + n, report.id, 5 + n, None, f"Debt of {report.company} fell.", 2.0 - n) for n, report in enumerate(reports)]
    sources = [Source(n, report, hit) for n, (report, hit) in enumerate(zip(reports, hits), start=1)]
    return Answer("Did debt fall?", [r.id for r in reports], text, sources[:1], sources[1:], hits, Checks([1], [], ["7%"]),
                  refused_by, None, {"search": 1.5, "first_word": 20.0, "total": 24.0},
                  ReplyStats(18.5, 40, 10.0, 900, 0, 700, "stop", "qwen"))


def refused_early(refused_by, found=()):
    return Answer("What changed?", [1, 2], REFUSAL, [], [], list(found), Checks([], [], []), refused_by, None,
                  {"search": None, "first_word": None, "total": 0.1}, None)


def saved(folder):
    return {file.stem: json.loads(file.read_text(encoding="utf-8")) for file in folder.glob("*.json")
            if file.name != "to-delete.json"}


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "traces"


# ---------- saving ----------

def test_a_trace_holds_everything_needed_to_explain_an_answer(folder):
    id = Traces(folder, FakeLangfuse()).save(answer(ACME, OTHER))
    trace = saved(folder)[id]
    assert (trace["question"], trace["text"], trace["refused_by"]) == ("Did debt fall?", "Debt fell [1].", None)
    assert trace["found"] == [{"passage_id": 10, "report_id": 1, "page": 5, "score": 2.0},
                              {"passage_id": 11, "report_id": 2, "page": 6, "score": 1.0}]
    assert trace["sources"] == [{"number": 1, "name": "Acme 2025, page 5", "report_id": 1, "page": 5, "score": 2.0,
                                 "text": "Debt of Acme fell."}]
    assert [source["name"] for source in trace["dropped"]] == ["Other 2024, page 6"]
    assert trace["checks"] == {"cited": [1], "not_given": [], "figures_not_found": ["7%"]}
    assert trace["seconds"] == {"search": 1.5, "first_word": 20.0, "total": 24.0}
    assert trace["stats"]["tokens"] == 40 and trace["time"]


def test_langfuse_gets_a_step_for_the_search_and_one_for_qwen(folder):
    client = FakeLangfuse()
    id = Traces(folder, client).save(answer(ACME, OTHER))
    [trace] = client.traces
    assert trace.what["id"] == id and trace.what["input"]["question"] == "Did debt fall?"
    assert trace.what["output"] == "Debt fell [1]." and trace.what["metadata"]["figures_not_found"] == ["7%"]
    search, qwen = trace.steps
    assert search.what["as_type"] == "retriever" and [hit["page"] for hit in search.what["output"]] == [5, 6]
    assert qwen.what["as_type"] == "generation" and qwen.what["model"] == "qwen"
    assert "Debt of Acme fell." in qwen.what["input"][1]["content"]
    assert qwen.what["usage_details"] == {"input": 900, "output": 40}


def test_langfuse_shows_how_long_each_step_really_took(folder, monkeypatch):
    monkeypatch.setattr("rag.traces.time.time_ns", lambda: 1000 * SECOND)
    client = FakeLangfuse()
    Traces(folder, client).save(answer(ACME))
    [trace] = client.traces
    search, qwen = trace.steps
    assert [step.ended / SECOND - 1000 for step in (trace, search, qwen)] == [24.0, 1.5, 22.5]
    assert qwen.what["completion_start_time"].timestamp() == 1018.5


@pytest.mark.parametrize("found, steps", [([], 0), ([Hit(1, 1, 5, None, "Debt.", -9.5)], 1)])
def test_a_question_refused_without_qwen_has_no_step_for_it(folder, found, steps):
    client = FakeLangfuse()
    refusal = refused_early("search" if found else "topic", found)
    refusal.seconds["search"] = 1.0 if found else None
    Traces(folder, client).save(refusal)
    assert len(client.traces[0].steps) == steps and all(step.ended for step in client.traces[0].steps)


def test_it_is_saved_here_before_it_is_sent(folder):
    client = FakeLangfuse(folder)
    Traces(folder, client).save(answer(ACME))
    assert client.saved_first == [True]


def test_it_works_without_langfuse(folder):
    first, second = (Traces(folder, None).save(answer(ACME)) for _ in range(2))
    assert first != second and len(list(folder.glob("*.json"))) == 2


def test_a_langfuse_problem_changes_nothing_and_never_shows_a_key(folder, caplog):
    with caplog.at_level(logging.DEBUG):
        id = Traces(folder, FakeLangfuse(broken=RuntimeError("refused sk-lf-secret"))).save(answer(ACME))
    assert saved(folder)[id]["text"] == "Debt fell [1]."
    assert "RuntimeError" in caplog.text and "sk-lf" not in caplog.text


def test_nothing_is_sent_if_it_could_not_be_saved(tmp_path, caplog):
    (tmp_path / "file").write_text("")
    client = FakeLangfuse()
    traces = Traces(tmp_path / "traces", client)
    traces.folder = tmp_path / "file"  # a file can't hold other files
    assert traces.save(answer(ACME)) and client.traces == [] and "not saved" in caplog.text


# ---------- deleting ----------

def test_removing_a_report_deletes_only_the_traces_that_quote_it(folder):
    client = FakeLangfuse()
    traces = Traces(folder, client)
    acme, other, both, neither = [traces.save(a) for a in (answer(ACME), answer(OTHER), answer(ACME, OTHER), refused_early("topic"))]
    traces.remove_report(ACME.id)
    assert traces.finish_deleting() is None
    assert saved(folder).keys() == {other, neither} and set(client.deleted) == {acme, both}
    assert not (folder / "to-delete.json").exists()


def test_deletions_wait_until_langfuse_can_be_reached(folder):
    client = FakeLangfuse()
    id = Traces(folder, client).save(answer(ACME))
    client.broken = ConnectionError("no internet")
    traces = Traces(folder, client)
    traces.remove_report(ACME.id)
    assert saved(folder) == {}  # gone from here at once
    assert "1 question" in traces.finish_deleting() and client.deleted == []
    client.broken = None
    assert Traces(folder, client).finish_deleting() is None and client.deleted == [id]
    assert Traces(folder, client).finish_deleting() is None and client.deleted == [id]  # only once


def test_a_key_that_may_not_delete_is_explained(folder):
    """Waiting would never help, so the message must not blame the connection."""
    refused = RuntimeError("no traces:delete permission for sk-lf-secret")
    refused.status_code = 403
    client = FakeLangfuse()
    traces = Traces(folder, client)
    id = traces.save(answer(ACME))
    client.broken = refused
    traces.remove_report(ACME.id)
    message = traces.finish_deleting()
    assert "1 question" in message and "Full access" in message and "sk-lf" not in message
    client.broken = None  # as if .env now has another key
    assert traces.finish_deleting() is None and client.deleted == [id]


def test_deletions_wait_until_there_are_keys_again(folder):
    client = FakeLangfuse()
    id = Traces(folder, client).save(answer(ACME))
    without = Traces(folder, None)
    without.remove_report(ACME.id)
    assert "1 question" in without.finish_deleting()
    assert Traces(folder, client).finish_deleting() is None and client.deleted == [id]


def test_traces_that_were_never_sent_need_no_deleting_there(folder):
    traces = Traces(folder, None)
    traces.save(answer(ACME))
    traces.remove_report(ACME.id)
    assert traces.finish_deleting() is None and list(folder.glob("*.json")) == []


def test_waiting_deletions_are_added_to(folder):
    client = FakeLangfuse()
    traces = Traces(folder, client)
    ids = [traces.save(answer(ACME)), traces.save(answer(OTHER))]
    client.broken = ConnectionError()
    traces.remove_report(ACME.id)
    traces.finish_deleting()
    traces.remove_report(OTHER.id)
    assert "2 questions" in traces.finish_deleting()
    client.broken = None
    traces.finish_deleting()
    assert set(client.deleted) == set(ids)


# ---------- with the assistant ----------

@pytest.fixture
def index(tmp_path):
    return ReportIndex(tmp_path / "data", FakeEmbedder(), FakeReranker())


@pytest.fixture
def acme(index, tmp_path):
    return index.add(make_pdf(tmp_path / "acme.pdf", ["Net debt fell. " + "The directors reviewed this in the year. " * 3]), "Acme", 2025)


def test_every_answer_is_saved_and_goes_with_its_report(index, acme, folder):
    client = FakeLangfuse()
    with FakeQwen(words=("Yes [1].",)) as fake:
        assistant = Assistant(index, LLMClient(fake.url), Traces(folder, client))
        *_, last = assistant.ask("Did debt fall?", [acme.id])
        [trace] = saved(folder).values()
        assert trace["text"] == last.text == "Yes [1]."
        assert assistant.remove(acme.id) is None
    assert index.reports() == [] and saved(folder) == {} and len(client.deleted) == 1


def test_refusals_by_code_are_saved_too(index, acme, folder, monkeypatch):
    monkeypatch.setattr("rag.answer.CLOSE_ENOUGH", 100)
    list(Assistant(index, LLMClient("http://127.0.0.1:9"), Traces(folder, FakeLangfuse())).ask("Did debt fall?", [acme.id]))
    assert [trace["refused_by"] for trace in saved(folder).values()] == ["search"]


def test_a_report_removed_during_an_answer_leaves_no_trace(index, acme, folder):
    with FakeQwen(words=("Yes", " [1].")) as fake:
        assistant = Assistant(index, LLMClient(fake.url), Traces(folder, FakeLangfuse()))
        parts = assistant.ask("Did debt fall?", [acme.id])
        next(parts), next(parts)
        assistant.remove(acme.id)
        *_, last = parts
    assert last.text == "Yes [1]." and saved(folder) == {}


def test_starting_again_clears_what_a_crash_left(index, acme, folder):
    """The report went, but the program stopped before its traces did."""
    client = FakeLangfuse()
    traces = Traces(folder, client)
    kept = traces.save(answer(Report(acme.id, "Acme", 2025, 1, 1)))
    gone = traces.save(answer(Report(acme.id + 1, "Other", 2024, 1, 1)))
    assert Assistant(index, LLMClient("http://127.0.0.1:9"), traces).tidy_up() is None
    assert saved(folder).keys() == {kept} and client.deleted == [gone]


def test_removing_works_without_traces(index, acme):
    assistant = Assistant(index, LLMClient("http://127.0.0.1:9"))
    assert assistant.remove(acme.id) is None and index.reports() == [] and assistant.tidy_up() is None
