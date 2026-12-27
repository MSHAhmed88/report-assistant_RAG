import json

import numpy as np
import pytest

from evals.exact_check import compare, exact_closest, overlap
from evals.questions import Expected, Question
from rag.index import ReportIndex
from tests.fake_embedder import FakeEmbedder
from tests.pdfs import make_pdf


@pytest.mark.parametrize("exact, found, share", [
    ([1, 2, 3], [3, 1, 9], 2 / 3), ([1, 2, 3], [3, 2, 1], 1), ([1, 2], [], 0), ([], [], 1),
])
def test_overlap(exact, found, share):
    assert overlap(exact, found) == pytest.approx(share)


def test_exact_closest_compares_every_passage():
    rows = np.array([[0, 1], [1, 0], [0.8, 0.6]], dtype="float32")
    assert exact_closest(np.array([1, 0], dtype="float32"), [10, 11, 12], rows, 2) == [11, 12]
    assert exact_closest(np.array([1, 0], dtype="float32"), [10, 11, 12], rows, 5) == [11, 12, 10]


def test_comparison_is_saved_and_says_what_was_timed(tmp_path, capsys):
    index = ReportIndex(tmp_path / "data", FakeEmbedder())
    text = " The directors reviewed this matter during the year and will report on it again in the next one."
    pdf = make_pdf(tmp_path / "a.pdf", ["Net debt fell." + text, "Cyber risks grew." + text, "Sales grew." + text])
    asked, embed = [], index.embedder.embed_question
    index.embedder.embed_question = lambda text: asked.append(text) or embed(text)
    ids = {"acme-2025": index.add(pdf, "Acme", 2025).id}
    question = Question("debt", "single", "test", "How much does Acme owe?", ("acme-2025",),
                        (Expected("acme-2025", (1,), "debt fell"),))
    saved = json.loads(compare(index, [question], ids, tmp_path / "results").read_text(encoding="utf-8"))
    assert asked == ["How much does owe?"]  # the same words the app would search for
    assert saved["overlap"] == 1 and saved["ChromaDB"]["found"] == saved["exact"]["found"] == 1
    assert saved["questions"] == 1 and saved["settings"]["index"] == "data"
    assert "doesn't include loading" in capsys.readouterr().out
