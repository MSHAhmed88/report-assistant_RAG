from types import SimpleNamespace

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


def test_the_model_is_told_which_part_is_the_question(reranker, monkeypatch):
    model, seen = reranker._model, {}
    session = model._session
    monkeypatch.setattr(model, "_session", SimpleNamespace(
        run=lambda names, values: seen.update(values) or session.run(names, values)))
    question, passage = "What is net debt?", "Net debt fell sharply after the sale of two factories."
    reranker.rate(question, [passage])
    # The model was trained on [start] question [end] passage [end], with the first part marked 0 and the second 1
    assert seen["token_type_ids"][0].tolist() == (
        [0] * (model.count_tokens(question) + 2) + [1] * (model.count_tokens(passage) + 1))


def test_nothing_to_rate(reranker):
    assert reranker.rate("What is net debt?", []).shape == (0,)


def test_missing_model_says_how_to_download_it(monkeypatch):
    monkeypatch.setattr(reranker_module, "REVISION", "0" * 40)
    with pytest.raises(ReportError, match="hf download cross-encoder"):
        Reranker()
