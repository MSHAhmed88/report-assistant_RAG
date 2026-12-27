import numpy as np
import pytest

from rag import reranker as reranker_module
from rag.ingest import ReportError
from rag.reranker import Reranker


@pytest.fixture(scope="module")
def reranker():
    try:
        return Reranker()
    except ReportError as e:
        pytest.skip(str(e))


def test_the_passage_that_answers_scores_highest(reranker):
    scores = reranker.rate("How long is the product warranty?", [
        "The company sells products in many countries.",
        "We repair or replace faulty products for up to three years.",
        "Warranty liabilities are recorded in the accounts.",
    ])
    assert scores.shape == (3,) and int(np.argmax(scores)) == 1


def test_scores_do_not_depend_on_the_other_passages(reranker):
    alone = reranker.rate("What is net debt?", ["Net debt fell."])[0]
    assert reranker.rate("What is net debt?", ["Net debt fell.", "long " * 700])[0] == pytest.approx(alone, abs=1e-3)


def test_nothing_to_rate(reranker):
    assert reranker.rate("What is net debt?", []).shape == (0,)


def test_missing_model_says_how_to_download_it(monkeypatch):
    monkeypatch.setattr(reranker_module, "REVISION", "0" * 40)
    with pytest.raises(ReportError, match="hf download cross-encoder"):
        Reranker()
