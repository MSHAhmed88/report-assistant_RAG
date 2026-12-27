"""Stands in for the real re-ranker. It likes passages that mention factories."""
import numpy as np


class FakeReranker:
    def __init__(self):
        self.asked = []  # the question and the number of passages, for each call

    def rate(self, question: str, texts: list[str]) -> np.ndarray:
        self.asked.append((question, len(texts)))
        return np.array([5.0 if "factories" in text else -len(text) / 1000 for text in texts], dtype="float32")
