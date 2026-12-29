"""A stand-in for llama-server: same API, no model, almost no memory.

Run it by hand to try the page without Qwen:  python -m tests.fake_qwen
"""
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def count_tokens(messages):
    """A rough stand-in for Qwen's tokenizer."""
    return sum(len(m["content"]) // 4 + 5 for m in messages)


class FakeQwen:
    def __init__(self, port=0, words=("Hello", " from", " fake", " Qwen."), delay=0.0,
                 first_delay=0.0, mode="ok", finish="stop", later=None, yes=0.0, busy=0.0):
        self.words, self.delay, self.first_delay, self.mode = words, delay, first_delay, mode
        self.finish = finish
        self.later = later  # the words of every reply after the first, if they differ
        self.yes = yes  # how likely "yes" is when only the odds are asked for. None: neither word is likely
        self.busy = busy  # seconds before it even begins to answer, as when it is still reading another question
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"  # allows sending in chunks, as llama-server does

            def log_message(self, *args):
                pass

            def _json(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if fake.mode == "other_app":
                    self._json(404, {"error": "Cannot GET"})
                elif fake.mode == "loading":
                    self._json(503, {"error": {"message": "Loading model"}})
                else:
                    self._json(200, {"status": "ok"})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if fake.mode == "other_app":
                    return self._json(404, {"error": "Cannot POST"})
                if fake.mode == "loading":
                    return self._json(503, {"error": {"message": "Loading model"}})
                if self.path.endswith("/input_tokens"):
                    return self._json(200, {"input_tokens": count_tokens(json.loads(body)["messages"])})
                fake.requests.append(json.loads(body))
                time.sleep(fake.busy)
                if fake.requests[-1].get("logprobs"):
                    odds = {"The": 1.0} if fake.yes is None else {"Yes": fake.yes * 0.75, "yes": fake.yes * 0.25, "No": 1 - fake.yes}
                    likely = [{"token": word, "logprob": math.log(chance)} for word, chance in odds.items() if chance]
                    return self._json(200, {"choices": [{"logprobs": {"content": [{"top_logprobs": likely}]}}]})
                words = fake.words if fake.later is None or len(fake.requests) == 1 else fake.later
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    time.sleep(fake.first_delay)
                    self._event({"choices": [{"delta": {"role": "assistant", "content": None}}]})
                    for word in words:
                        self._event({"choices": [{"delta": {"content": word}}]})
                        time.sleep(fake.delay)
                    if fake.mode == "drop":
                        return  # connection closes with no [DONE]
                    if fake.mode == "stream_error":
                        self._event({"error": {"message": "out of memory"}})
                        return self._chunk(b"")
                    self._event({"choices": [{"finish_reason": fake.finish, "delta": {}}], "model": "fake", "timings": {
                        "cache_n": 7, "prompt_n": 3, "predicted_n": len(words), "predicted_per_second": 12.34}})
                    self._chunk(b"data: [DONE]\n\n")
                    self._chunk(b"")  # an empty chunk marks the end
                except OSError:
                    pass  # the client hung up, which is what Stop does

            def _event(self, data):
                self._chunk(b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n")

            def _chunk(self, raw):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


if __name__ == "__main__":
    text = ("This is the fake server, not Qwen. Inflation of 3% turns $100 into $103:\n\n"
            "$$P_1 = P_0 (1 + r)$$\n\n" + "It keeps talking so that you can try the Stop button. " * 12)
    words = [w + " " for w in text.split(" ")]
    print("Fake Qwen on http://127.0.0.1:8081 (Ctrl+C to stop)")
    FakeQwen(8081, words, delay=0.08, first_delay=1).server.serve_forever()
