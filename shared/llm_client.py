"""Talks to llama-server. Knows nothing about Gradio, so RAG and agents can use it too."""
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import requests

CONNECT_SECONDS = 5
# The longest silence we accept. Before the first word the model must read the whole
# prompt, which can take minutes on a CPU, so this is generous.
SILENCE_SECONDS = 300


# Qwen3.5's chat format puts this empty "thinking" part before each new reply, but leaves it out
# of earlier replies. Another model may need a different marker, or none.
NO_THINKING = "<think>\n\n</think>\n\n"


def as_first_read(messages: list[dict]) -> list[dict]:
    """Keep the marker in earlier replies, so they match what Qwen has already read.

    Otherwise it reads its whole last reply again before every follow-up, at about 30 tokens a second.
    """
    # The space stops the chat format from looking for thinking in the content and removing it.
    return [{**m, "reasoning_content": " ", "content": NO_THINKING + m["content"]}
            if m["role"] == "assistant" else m for m in messages]


@dataclass(frozen=True)
class Sampling:
    """How the model picks each next token from its list of likely ones."""
    temperature: float  # 0 always takes the likeliest; higher values even out the odds
    top_p: float        # consider only the likeliest tokens that together reach this probability
    top_k: int          # consider only this many of the likeliest tokens; 0 means no limit


class LLMError(Exception):
    """A problem described in words that can be shown to the user."""


class LLMClient:
    def __init__(self, server_url: str):
        self.server_url = server_url.rstrip("/")

    def is_ready(self) -> bool:
        """True only if this really is a llama-server with its model loaded."""
        try:
            reply = requests.get(f"{self.server_url}/health", timeout=2)
            return reply.ok and reply.json().get("status") == "ok"
        except (requests.RequestException, ValueError, AttributeError):
            return False

    def count_tokens(self, messages: list[dict]) -> int:
        """Exactly how many tokens these messages use, including the hidden markers around each one."""
        with self._connect("/v1/chat/completions/input_tokens", {"messages": as_first_read(messages)}) as response:
            try:
                return int(response.json()["input_tokens"])
            except (ValueError, KeyError, TypeError) as e:
                raise LLMError("Qwen's server could not count the tokens. It may need updating.") from e

    def stream_chat(self, messages: list[dict], sampling: Sampling, max_tokens: int,
                    report: dict | None = None) -> Iterator[str]:
        """Yield the reply piece by piece. Raises LLMError if anything goes wrong.

        If a dict is given as report, it is filled in at the end of the reply with the model's
        name, why it stopped ("finish_reason") and the server's own "timings".
        """
        body = {
            "messages": as_first_read(messages),
            "stream": True,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "max_tokens": max_tokens,
        }
        with self._connect("/v1/chat/completions", body) as response:
            yield from self._read_events(response, {} if report is None else report)

    def chance_of_yes(self, messages: list[dict]) -> float:
        """How likely "yes" is compared with "no" as the first word of the reply. 0 if neither is likely."""
        body = {"messages": as_first_read(messages), "temperature": 0, "top_p": 1, "top_k": 0, "max_tokens": 1,
                "logprobs": True, "top_logprobs": 20}
        with self._connect("/v1/chat/completions", body) as response:
            try:
                chances = {"yes": 0.0, "no": 0.0}
                for word in response.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
                    name = word["token"].strip().lower()
                    if name in chances:
                        chances[name] += math.exp(word["logprob"])
            except (ValueError, KeyError, IndexError, TypeError) as e:
                raise LLMError("Qwen's server could not say how sure it was. It may need updating.") from e
        total = sum(chances.values())
        return chances["yes"] / total if total else 0.0

    def _post(self, url: str, **options) -> requests.Response:
        return requests.post(url, **options)

    @contextmanager
    def _connect(self, path: str, body: dict) -> Iterator[requests.Response]:
        """Send a request, and turn every connection problem into an LLMError."""
        try:
            with self._post(f"{self.server_url}{path}", json=body, stream=True,
                            timeout=(CONNECT_SECONDS, SILENCE_SECONDS)) as response:
                self._check(response)
                yield response
        except requests.ConnectTimeout as e:
            raise LLMError("Qwen did not answer. Is scripts/start_qwen.sh running?") from e
        except requests.Timeout as e:
            raise LLMError("Qwen took too long to respond.") from e
        except requests.ConnectionError as e:
            raise LLMError("Could not connect to Qwen. Start it with scripts/start_qwen.sh.") from e
        except requests.RequestException as e:
            raise LLMError("The reply ended early because the connection to Qwen broke.") from e

    def _check(self, response: requests.Response) -> None:
        if response.ok:
            return
        if response.status_code == 503:
            raise LLMError("Qwen is still loading its model. Try again in a moment.")
        if response.status_code == 404:
            raise LLMError(f"Something answered at {self.server_url}, but it isn't Qwen. "
                           "Is another program using that port?")
        try:
            detail = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = f"HTTP {response.status_code}"
        raise LLMError(f"Qwen refused the request: {detail}")

    @staticmethod
    def _read_events(response: requests.Response, report: dict) -> Iterator[str]:
        """Decode Server-Sent Events: lines of 'data: {json}', finishing with 'data: [DONE]'."""
        for line in response.iter_lines():
            if not line.startswith(b"data: "):
                continue
            data = line[len(b"data: "):]
            if data == b"[DONE]":
                return
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if "error" in event:
                error = event["error"]
                detail = error.get("message") if isinstance(error, dict) else error
                raise LLMError(f"Qwen hit a problem: {detail}")
            choices = event.get("choices") or [{}]
            if choices[0].get("finish_reason"):
                report["finish_reason"] = choices[0]["finish_reason"]
            report.update({key: event[key] for key in ("model", "timings") if event.get(key)})
            # "delta" holds only what is new since the last event, not the text so far.
            piece = choices[0].get("delta", {}).get("content")
            if piece:
                yield piece
        raise LLMError("The reply ended early because the connection to Qwen broke.")
