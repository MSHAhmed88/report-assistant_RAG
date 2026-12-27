"""Runs small language models that are saved on this PC. Nothing is downloaded and nothing is sent anywhere."""
import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Padding, Tokenizer, Truncation

from rag.ingest import ReportError

LONGEST = 512  # tokens these models can read at once
THREADS = 3


class LocalModel:
    def __init__(self, name: str, revision: str, job: str):
        """job says what the model is for, in case it is missing. An exact revision means results can be repeated."""
        files = ("onnx/model.onnx", "tokenizer.json")
        try:
            model, tokenizer = (hf_hub_download(name, file, revision=revision, local_files_only=True) for file in files)
        except LocalEntryNotFoundError as e:
            raise ReportError(f"The {job} model isn't on this PC yet. To download it: "
                              f"hf download {name} {' '.join(files)} --revision {revision}") from e
        self._tokenizer = Tokenizer.from_file(tokenizer).compile()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.enable_cpu_mem_arena = False  # give memory back after each batch, because Qwen needs it
        self._session = onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False, padding=None, truncation=None).ids)

    def read(self, texts: list[str] | list[tuple[str, str]]) -> np.ndarray:
        """The model's output for a batch of texts, or of pairs of texts."""
        encoded = self._tokenizer.encode_batch(texts, padding=Padding(), truncation=Truncation(max_length=LONGEST))
        values = {
            "input_ids": np.array([e.ids for e in encoded], dtype="int64"),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype="int64"),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype="int64"),
        }
        return self._session.run(None, {name: values[name] for name in self._inputs})[0]
