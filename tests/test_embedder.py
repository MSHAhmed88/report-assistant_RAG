import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from rag import embedder as embedder_module, models
from rag.embedder import Embedder
from rag.ingest import ReportError
from tests.fake_embedder import FakeEmbedder


@pytest.fixture(scope="module")
def embedder():
    try:
        return Embedder()
    except ReportError as e:
        pytest.skip(str(e))


def test_meaning_beats_shared_words(embedder):
    question = embedder.embed_question("How much money does the company owe?")
    debt, other = embedder.embed_passages(["Total borrowings were lower at year end.",
                                           "The company opened a new office."])
    assert question @ debt > question @ other


def test_embedding_comes_from_the_first_token(embedder):
    # Saved from a correct run. Averaging all the tokens, a common mistake with this model, starts -0.0274, -0.0121.
    row = embedder.embed_passages(["Net debt fell sharply."])[0]
    assert np.allclose(row[:6], [-0.0199, -0.0084, -0.0431, 0.0126, 0.0761, 0.0073], atol=2e-3)


def test_embeddings_have_length_one(embedder):
    rows = embedder.embed_passages(["short", "a much longer passage " * 40])
    assert rows.shape == (2, 384) and rows.dtype == np.float32
    assert np.allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-5)


def test_padding_does_not_change_an_embedding(embedder):
    alone = embedder.embed_passages(["net debt"])[0]
    assert np.allclose(alone, embedder.embed_passages(["net debt", "long " * 200])[0], atol=1e-4)


def test_embeddings_keep_the_order_of_the_passages(embedder):
    texts = [f"{'word ' * (40 - n)}number {n}" for n in range(20)]  # more than one batch, longest first
    rows = embedder.embed_passages(texts)
    for n in (0, 15, 16, 19):
        assert np.allclose(rows[n], embedder.embed_passages([texts[n]])[0], atol=1e-4)


def test_questions_get_the_models_instruction_and_passages_do_not(embedder):
    text = "What is net debt?"
    prefixed = "Represent this sentence for searching relevant passages: " + text
    question = embedder.embed_question(text)
    assert question.shape == (384,)
    assert np.allclose(question, embedder.embed_passages([prefixed])[0], atol=1e-4)
    assert not np.allclose(question, embedder.embed_passages([text])[0], atol=1e-2)


def test_no_passages_gives_no_rows(embedder):
    assert embedder.embed_passages([]).shape == (0, 384)


def test_text_longer_than_the_model_allows_is_accepted(embedder):
    text = "word " * 2000
    assert embedder.embed_passages([text]).shape == (1, 384)
    assert embedder.count_tokens(text) >= 2000  # counted in full, so split_pages can shorten it


def test_missing_model_says_how_to_download_it(monkeypatch):
    monkeypatch.setattr(embedder_module, "REVISION", "0" * 40)
    with pytest.raises(ReportError, match="hf download"):
        Embedder()


def test_fake_embedder_groups_words_by_meaning():
    fake = FakeEmbedder()
    question = fake.embed_question("How much is owed?")
    debt, cyber = fake.embed_passages(["Borrowings fell.", "Hackers were blocked."])
    assert question @ debt > 0.9 and question @ cyber < 0.1


def test_the_end_of_a_full_passage_still_counts(embedder):
    start = "word " * 240
    assert 240 <= embedder.count_tokens(start) <= 250
    debt, sales = embedder.embed_passages([start + "debt", start + "sales"])
    assert not np.allclose(debt, sales, atol=1e-4)


def test_nothing_is_downloaded(monkeypatch):
    asked = []

    def record(*args, **options):
        asked.append(options)
        raise LocalEntryNotFoundError("not here")
    monkeypatch.setattr(models, "hf_hub_download", record)
    with pytest.raises(ReportError):
        Embedder()
    assert asked[0]["local_files_only"] is True
