"""Turns text into embeddings: lists of numbers that are close together when the meanings are."""
import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Padding, Tokenizer, Truncation

from rag.ingest import ReportError

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"  # an exact version, so results can be repeated
DOWNLOAD = f"hf download {MODEL} onnx/model.onnx tokenizer.json --revision {REVISION}"

# The model was trained with this in front of questions, and nothing in front of passages.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "

LONGEST = 512  # tokens the model can read at once
BATCH = 16
THREADS = 3


class Embedder:
    SIZE = 384

    def __init__(self):
        """Load the model from this PC. Nothing is downloaded and nothing is sent anywhere."""
        try:
            model, tokenizer = (hf_hub_download(MODEL, name, revision=REVISION, local_files_only=True)
                                for name in ("onnx/model.onnx", "tokenizer.json"))
        except LocalEntryNotFoundError as e:
            raise ReportError(f"The embedding model isn't on this PC yet. To download it: {DOWNLOAD}") from e

        self._tokenizer = Tokenizer.from_file(tokenizer).compile()

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.enable_cpu_mem_arena = False  # give memory back after each batch, because Qwen needs it
        self._session = onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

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
        return len(self._tokenizer.encode(text, add_special_tokens=False, padding=None, truncation=None).ids)

    def _embed(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts, padding=Padding(), truncation=Truncation(max_length=LONGEST))
        values = {
            "input_ids": np.array([e.ids for e in encoded], dtype="int64"),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype="int64"),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype="int64"),
        }
        output = self._session.run(None, {name: values[name] for name in self._inputs})[0]
        first = output[:, 0]  # this model puts the meaning of the whole text in its first token
        return first / np.linalg.norm(first, axis=1, keepdims=True)
