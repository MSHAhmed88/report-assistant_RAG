"""Reads a question and a passage together, and rates how well the passage answers the question.

This is more accurate than comparing embeddings, which are made without seeing the question, but much slower.
So it is only used to put the best few passages in order.
"""
import numpy as np

from rag.models import LocalModel

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class Reranker:
    def __init__(self):
        self._model = LocalModel(MODEL, REVISION, "re-ranking")

    def rate(self, question: str, texts: list[str]) -> np.ndarray:
        """One score for each text. Higher is better."""
        if not texts:
            return np.zeros(0, dtype="float32")
        return self._model.read([(question, text) for text in texts]).reshape(-1)
