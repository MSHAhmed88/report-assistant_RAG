"""ChromaDB: one embedding for each passage, under the same id as in SQLite, and meaning search."""
from collections import Counter
from pathlib import Path

import chromadb
import numpy as np


class VectorStore:
    def __init__(self, folder: Path):
        self._client = chromadb.PersistentClient(folder, settings=chromadb.Settings(anonymized_telemetry=False))
        # No embedding function: the app supplies every embedding, so ChromaDB never downloads a model of its own
        self._collection = self._client.get_or_create_collection(
            "passages", embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
        self.batch = self._client.get_max_batch_size()

    def add(self, report_id: int, passage_ids: list[int], embeddings: np.ndarray) -> None:
        for start in range(0, len(passage_ids), self.batch):
            ids = [str(passage_id) for passage_id in passage_ids[start:start + self.batch]]
            self._collection.add(ids=ids, embeddings=embeddings[start:start + self.batch],
                                 metadatas=[{"report_id": report_id}] * len(ids))

    def remove(self, report_id: int) -> None:
        self._collection.delete(where={"report_id": report_id})

    def counts(self) -> dict[int, int]:
        """How many embeddings each report has."""
        return dict(Counter(row["report_id"] for row in self._collection.get(include=["metadatas"])["metadatas"]))

    def report_ids(self) -> set[int]:
        return set(self.counts())

    def all(self, report_ids: list[int]) -> tuple[list[int], np.ndarray]:
        """Every passage id in these reports, and their embeddings in the same order."""
        saved = self._collection.get(where={"report_id": {"$in": report_ids}}, include=["embeddings"])
        return [int(passage_id) for passage_id in saved["ids"]], np.asarray(saved["embeddings"], dtype="float32")

    def closest(self, embedding: np.ndarray, report_ids: list[int], limit: int) -> list[tuple[int, float]]:
        """Passage ids and their similarity to the embedding, best first. 1 means the same meaning."""
        if not report_ids:
            return []
        found = self._collection.query(query_embeddings=[embedding], n_results=limit,
                                       where={"report_id": {"$in": report_ids}}, include=["distances"])
        return [(int(passage_id), 1 - distance) for passage_id, distance in zip(found["ids"][0], found["distances"][0])]
