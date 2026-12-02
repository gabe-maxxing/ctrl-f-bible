"""Torch-free query encoders for the low-memory experiments.

- OnnxMiniLM: the same all-MiniLM-L6-v2 weights run through onnxruntime (fp32 or dynamic int8),
  HF `tokenizers` for tokenisation, mean pooling + L2 norm (matches sentence-transformers).
- Static: model2vec static embeddings (no transformer at query time; a lookup table + mean).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


class OnnxMiniLM:
    def __init__(self, variant: str = "qint8_avx512", max_len: int = 256):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        f = "minilm_model.onnx" if variant == "fp32" else f"minilm_model_{variant}.onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False          # smaller resident footprint
        self.sess = ort.InferenceSession(str(MODELS / f), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(MODELS / "minilm_tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        self.tok.enable_padding()
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        h = self.sess.run(None, feed)[0]                       # (b, t, 384)
        m = mask[..., None].astype(np.float32)
        v = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)

    def encode(self, q: str) -> np.ndarray:
        return self.encode_batch([q])[0]


class Static:
    def __init__(self, name: str = "potion-retrieval-32M"):
        from model2vec import StaticModel
        self.m = StaticModel.from_pretrained(str(MODELS / name))

    def encode_batch(self, texts):
        v = self.m.encode(texts, show_progress_bar=False).astype(np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)

    def encode(self, q):
        return self.encode_batch([q])[0]
