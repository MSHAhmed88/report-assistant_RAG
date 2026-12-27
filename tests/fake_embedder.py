"""Stands in for the real model, so that most tests are quick and need no download."""
import re

import numpy as np

# Words in the same group mean nearly the same thing, so they share a direction.
CONCEPTS = [
    {"debt", "owe", "owed", "owes", "borrowings", "loans"},
    {"cyber", "hackers", "attacks", "breach"},
    {"staff", "employees", "workers"},
    {"revenue", "sales"},
]


class FakeEmbedder:
    SIZE = 384

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.array([self._embed(text) for text in texts], dtype="float32").reshape(-1, self.SIZE)

    def embed_question(self, text: str) -> np.ndarray:
        return self._embed(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _embed(self, text: str) -> np.ndarray:
        row = np.zeros(self.SIZE, dtype="float32")
        for word in re.findall(r"\w+", text.lower()):
            for axis, concept in enumerate(CONCEPTS):
                row[axis] += word in concept
        if not row.any():
            row[-1] = 1  # about none of the concepts, and so unlike all of them
        return row / np.linalg.norm(row)
