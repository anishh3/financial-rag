"""Torch-free inference for the embedding model and the cross-encoder reranker.

The deployed service cannot ship PyTorch (the bundle limit is far smaller than
torch plus CUDA), so queries are embedded and reranked with ONNX Runtime using
the same two models the vector index was built with:

- sentence-transformers/all-MiniLM-L6-v2   -> models/embedder
- cross-encoder/ms-marco-MiniLM-L-6-v2     -> models/reranker

Each directory holds ``model.onnx`` and ``tokenizer.json`` from the model's
Hugging Face repo (``onnx/model.onnx``). They are committed so the deployed
service never downloads anything at request time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


BATCH_SIZE = 32


class _OnnxModel:
    def __init__(self, model_dir: Path, max_length: int) -> None:
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        for path in (model_path, tokenizer_path):
            if not path.exists():
                raise FileNotFoundError(f"Missing model file: {path}")

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def _run(self, encodings: list) -> tuple[np.ndarray, np.ndarray]:
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array(
                [e.type_ids for e in encodings], dtype=np.int64
            )
        output = self.session.run(None, feeds)[0]
        return output, attention_mask


class OnnxEmbedder(_OnnxModel):
    """all-MiniLM-L6-v2: mean pooling over tokens, then L2 normalisation."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(model_dir, max_length=256)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            encodings = self.tokenizer.encode_batch(texts[start:start + BATCH_SIZE])
            hidden, mask = self._run(encodings)
            mask = mask[:, :, None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            vectors.append(pooled / norms)
        return np.vstack(vectors).astype(np.float32)


class OnnxCrossEncoder(_OnnxModel):
    """ms-marco-MiniLM-L-6-v2: one relevance logit per (query, passage) pair."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__(model_dir, max_length=512)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(pairs), BATCH_SIZE):
            encodings = self.tokenizer.encode_batch(pairs[start:start + BATCH_SIZE])
            logits, _ = self._run(encodings)
            scores.extend(float(value) for value in logits.reshape(len(encodings), -1)[:, 0])
        return scores
