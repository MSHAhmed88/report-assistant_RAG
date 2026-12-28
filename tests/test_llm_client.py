import pytest

from shared.llm_client import NO_THINKING, LLMClient, LLMError, Sampling
from tests.fake_qwen import FakeQwen, count_tokens

ASK = [{"role": "user", "content": "hi"}]


def ask(url):
    return LLMClient(url).stream_chat(ASK, Sampling(temperature=0.3, top_p=0.9, top_k=40), max_tokens=800)


def test_streams_pieces_in_order_and_sends_settings():
    with FakeQwen(words=("Caf", "é", " £5")) as qwen:
        assert list(ask(qwen.url)) == ["Caf", "é", " £5"]
        sent = qwen.requests[0]
    assert sent["messages"] == ASK
    assert (sent["stream"], sent["temperature"], sent["top_p"], sent["top_k"], sent["max_tokens"]) == (
        True, 0.3, 0.9, 40, 800)


@pytest.mark.parametrize("yes, share", [(0.8, 0.8), (0.0, 0.0), (1.0, 1.0), (None, 0.0)])
def test_the_chance_of_yes_leaves_out_every_other_word(yes, share):
    with FakeQwen(yes=yes) as qwen:
        assert LLMClient(qwen.url).chance_of_yes(ASK) == pytest.approx(share)
        [sent] = qwen.requests
    assert (sent["max_tokens"], sent["temperature"], sent["messages"]) == (1, 0, ASK)


def test_odds_that_are_missing_are_explained(monkeypatch):
    with FakeQwen() as qwen:
        monkeypatch.setattr("tests.fake_qwen.math.log", lambda chance: None)
        with pytest.raises(LLMError, match="how sure"):
            LLMClient(qwen.url).chance_of_yes(ASK)


def test_counts_tokens():
    with FakeQwen() as qwen:
        assert LLMClient(qwen.url).count_tokens(ASK) == 5 and qwen.requests == []
    with pytest.raises(LLMError, match="start_qwen.sh"):
        LLMClient(qwen.url).count_tokens(ASK)


def test_earlier_replies_keep_the_marker_qwen_has_already_read():
    chat = [{"role": "system", "content": "s"}, *ASK, {"role": "assistant", "content": "Hello"}, *ASK]
    with FakeQwen() as qwen:
        client = LLMClient(qwen.url)
        list(client.stream_chat(chat, Sampling(0, 1, 1), 10))
        sent = qwen.requests[0]["messages"]
        assert client.count_tokens(chat) == count_tokens(sent)  # what is counted is what is sent
    assert sent == [chat[0], chat[1], {"role": "assistant", "reasoning_content": " ", "content": NO_THINKING + "Hello"},
                    chat[3]]
    assert chat[2]["content"] == "Hello"  # the saved chat is untouched


def test_server_not_running():
    with FakeQwen() as qwen:
        url = qwen.url
    assert LLMClient(url).is_ready() is False
    with pytest.raises(LLMError, match="start_qwen.sh"):
        list(ask(url))


def test_another_program_on_the_port():
    with FakeQwen(mode="other_app") as qwen:
        assert LLMClient(qwen.url).is_ready() is False
        with pytest.raises(LLMError, match="another program"):
            list(ask(qwen.url))


def test_model_still_loading():
    with FakeQwen(mode="loading") as qwen:
        assert LLMClient(qwen.url).is_ready() is False
        with pytest.raises(LLMError, match="still loading"):
            list(ask(qwen.url))


@pytest.mark.parametrize("mode, message", [("drop", "ended early"), ("stream_error", "out of memory")])
def test_failure_part_way_keeps_earlier_pieces(mode, message):
    pieces = []
    with FakeQwen(mode=mode) as qwen, pytest.raises(LLMError, match=message):
        for piece in ask(qwen.url):
            pieces.append(piece)
    assert "".join(pieces) == "Hello from fake Qwen."


def test_ready():
    with FakeQwen() as qwen:
        assert LLMClient(qwen.url).is_ready() is True
