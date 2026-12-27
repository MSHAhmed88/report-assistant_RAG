"""Turns text into embeddings: lists of numbers that are close together when the meanings are."""
import numpy as np

from rag.models import LocalModel

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"

# The model was trained with this in front of questions, and nothing in front of passages.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "

BATCH = 16


class Embedder:
    SIZE = 384

    def __init__(self):
        self._model = LocalModel(MODEL, REVISION, "embedding")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """One row for each text, in the same order."""
        rows = np.zeros((len(texts), self.SIZE), dtype="float32")
        shortest_first = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths need less padding
        for start in range(0, len(texts), BATCH):
            chosen = shortest_first[start:start + BATCH]
            rows[chosen] = self._embed([texts[i] for i in chosen])
        return rows

    def embed_question(self, text: str) -> np.ndarray:
        return self._embed([QUESTION_PREFIX + text])[0]

    def count_tokens(self, text: str) -> int:
        return self._model.count_tokens(text)

    def _embed(self, texts: list[str]) -> np.ndarray:
        first = self._model.read(texts)[:, 0]  # this model puts the meaning of the whole text in its first token
        return first / np.linalg.norm(first, axis=1, keepdims=True)
