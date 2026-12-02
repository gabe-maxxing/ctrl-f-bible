"""Low-memory experiments: product quantization (PQ/OPQ), PCA+1-bit, compressed query encoders.

Build (faiss only at build time):   python -m ctrlf.lowmem build <dataset>
Serving uses only numpy + onnxruntime/model2vec, so faiss is never charged to the serving cgroup.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .data import ROOT, load
from .methods import BM25, Method, Rules, fts_query, rrf, terms, FUSE_DEPTH

PQ_M = (8, 16, 24, 48, 96)     # bytes per vector for 384-d MiniLM (8 bits per sub-code)
OPQ_M = (16, 48)
PCA_DIMS = (128, 64)
STATIC = {"s32": ("potion-retrieval-32M", 512), "s8": ("potion-base-8M", 256)}
SEED = 13


def lm_dir(ds):
    d = ROOT / "indexes" / ("bible" if ds.startswith("bible") else ds) / "lowmem"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ build
def _train_pq(x, M, opq=False):
    import faiss
    d = x.shape[1]
    faiss.omp_set_num_threads(2)
    R = None
    xt = x
    if opq:
        o = faiss.OPQMatrix(d, M)
        o.niter = 25
        o.train(x)
        R = faiss.vector_to_array(o.A).reshape(d, d).astype(np.float32)
        xt = x @ R.T
    pq = faiss.ProductQuantizer(d, M, 8)
    pq.cp.seed = SEED
    pq.train(xt)
    codes = pq.compute_codes(xt)
    cb = faiss.vector_to_array(pq.centroids).reshape(M, 256, d // M).astype(np.float32)
    return cb, codes, R


def build(name):
    out = lm_dir(name)
    idx = out.parent
    E = np.load(idx / "emb_f32.npy")
    stats = {}
    for M in PQ_M:
        t = time.perf_counter()
        cb, codes, _ = _train_pq(E, M)
        np.save(out / f"pq{M}_codes.npy", codes); np.save(out / f"pq{M}_cb.npy", cb)
        stats[f"pq{M}"] = {"build_s": time.perf_counter() - t, "code_bytes": codes.nbytes, "ssd_bytes": codes.nbytes + cb.nbytes}
    for M in OPQ_M:
        t = time.perf_counter()
        cb, codes, R = _train_pq(E, M, opq=True)
        np.save(out / f"opq{M}_codes.npy", codes); np.save(out / f"opq{M}_cb.npy", cb); np.save(out / f"opq{M}_R.npy", R)
        stats[f"opq{M}"] = {"build_s": time.perf_counter() - t, "code_bytes": codes.nbytes, "ssd_bytes": codes.nbytes + cb.nbytes + R.nbytes}
    for k in PCA_DIMS:
        t = time.perf_counter()
        mu = E.mean(0)
        _, _, Vt = np.linalg.svd(E - mu, full_matrices=False)
        P = Vt[:k].astype(np.float32)
        codes = np.packbits(((E - mu) @ P.T) > 0, axis=1)
        np.save(out / f"pca{k}_P.npy", P); np.save(out / f"pca{k}_mu.npy", mu.astype(np.float32)); np.save(out / f"pca{k}b1_codes.npy", codes)
        stats[f"pca{k}b1"] = {"build_s": time.perf_counter() - t, "code_bytes": codes.nbytes, "ssd_bytes": codes.nbytes + P.nbytes}
    # static-embedding corpora (model2vec): own vector space, embedded at build time
    ds = load(name)
    from .encoders import Static
    for tag, (model, dim) in STATIC.items():
        t = time.perf_counter()
        S = Static(model).encode_batch(ds.texts)
        np.save(out / f"{tag}_f32.npy", S)
        enc_s = time.perf_counter() - t
        stats[f"{tag}_f32"] = {"build_s": enc_s, "code_bytes": S.nbytes, "ssd_bytes": S.nbytes}
        M = 16
        cb, codes, _ = _train_pq(S, M)
        np.save(out / f"{tag}_pq{M}_codes.npy", codes); np.save(out / f"{tag}_pq{M}_cb.npy", cb)
        stats[f"{tag}_pq{M}"] = {"build_s": enc_s, "code_bytes": codes.nbytes, "ssd_bytes": codes.nbytes + cb.nbytes}
    json.dump(stats, open(out / "build_stats.json", "w"), indent=2)
    return stats


# ------------------------------------------------------------------ serving
class Enc:
    """Lazy query-encoder holder: 'onnx8', 'onnx32', 's32', 's8'."""
    def __init__(self, kind):
        from .encoders import OnnxMiniLM, Static
        self.kind = kind
        if kind == "onnx8":
            self.e = OnnxMiniLM("qint8_avx512")
        elif kind == "onnx32":
            self.e = OnnxMiniLM("fp32")
        else:
            self.e = Static(STATIC[kind][0])

    def __call__(self, q):
        return self.e.encode(q)


def topk(scores, k, larger=True):
    s = scores if larger else -scores
    k = min(k, len(s))
    top = np.argpartition(-s, k - 1)[:k]
    return top[np.lexsort((top, -s[top]))]


class LowMem(Method):
    enc_kind = "onnx8"
    index = "pq16"         # pqM | opqM | pcaKb1 | f32 | s32_f32 | s32_pq16 ...
    rescore = 0

    def load(self):
        self.enc = Enc(self.enc_kind)
        d = self.idx / "lowmem"
        ix = self.index
        self.kind = "f32" if ix.endswith("f32") else ("pca" if ix.startswith("pca") else "pq")
        if self.kind == "f32":
            p = self.idx / "emb_f32.npy" if ix == "f32" else d / f"{ix}.npy"
            self.E = np.load(p)
        elif self.kind == "pq":
            self.codes = np.load(d / f"{ix}_codes.npy")
            self.cb = np.load(d / f"{ix}_cb.npy")
            self.R = np.load(d / f"{ix}_R.npy") if ix.startswith("opq") else None
            self.M = self.cb.shape[0]
            self.offs = (np.arange(self.M) * 256).astype(np.int32)
        else:
            k = int(ix[3:].split("b")[0])
            self.P = np.load(d / f"pca{k}_P.npy"); self.mu = np.load(d / f"pca{k}_mu.npy")
            self.codes = np.load(d / f"pca{k}b1_codes.npy")
        if self.rescore:
            f = self.idx / "emb_f32.npy" if not ix.startswith("s") else d / f"{ix.split('_')[0]}_f32.npy"
            self.F = np.load(f, mmap_mode="r")    # full precision stays on SSD

    def scores(self, qv):
        if self.kind == "f32":
            return self.E @ qv
        if self.kind == "pq":
            x = qv @ self.R.T if self.R is not None else qv
            lut = np.einsum("mkd,md->mk", self.cb, x.reshape(self.M, -1)).ravel()   # (M*256,)
            return lut[self.codes.astype(np.int32) + self.offs].sum(1)
        qb = np.packbits(((qv - self.mu) @ self.P.T) > 0)
        return -np.bitwise_count(np.bitwise_xor(self.codes, qb)).sum(1, dtype=np.int32).astype(np.float32)

    def search_vec(self, qv, k):
        s = self.scores(qv)
        if not self.rescore:
            top = topk(s, k)
            return [(int(i), float(s[i])) for i in top]
        cand = np.sort(topk(s, self.rescore))
        r = np.asarray(self.F[cand]) @ qv
        o = np.argsort(-r, kind="stable")[:k]
        return [(int(cand[i]), float(r[i])) for i in o]

    def search(self, q, k=None):
        return self.search_vec(self.enc(q), k or self.k)


class LowMemHybrid(LowMem):
    """BM25 (+ rules on the Bible) fused with a low-memory dense side via RRF."""
    use_rules = False

    def load(self):
        super().load()
        self.lex = (Rules if self.use_rules else BM25)(self.idx)
        self.lex.load()

    def search(self, q, k=None):
        k = k or self.k
        ts = terms(q) + (self.lex.names(q) if self.use_rules else [])
        lex = self.lex.bm25(fts_query(ts), FUSE_DEPTH)
        return rrf(lex, self.search_vec(self.enc(q), FUSE_DEPTH))[:k]


def _m(enc, index, rescore=0, base=LowMem, **kw):
    return type(f"LM_{enc}_{index}_{rescore}", (base,), {"enc_kind": enc, "index": index, "rescore": rescore, **kw})


LOWMEM_METHODS = {
    "onnx32-f32": _m("onnx32", "f32"),
    "onnx8-f32": _m("onnx8", "f32"),
    **{f"onnx8-pq{M}": _m("onnx8", f"pq{M}") for M in PQ_M},
    "onnx8-opq16": _m("onnx8", "opq16"), "onnx8-opq48": _m("onnx8", "opq48"),
    "onnx8-pca128b1": _m("onnx8", "pca128b1"), "onnx8-pca64b1": _m("onnx8", "pca64b1"),
    "onnx8-pq8+rescore200": _m("onnx8", "pq8", 200),
    "onnx8-pq16+rescore200": _m("onnx8", "pq16", 200),
    "onnx8-pca64b1+rescore200": _m("onnx8", "pca64b1", 200),
    "static32-f32": _m("s32", "s32_f32"), "static32-pq16": _m("s32", "s32_pq16"),
    "static32-pq16+rescore200": _m("s32", "s32_pq16", 200),
    "static8-f32": _m("s8", "s8_f32"), "static8-pq16": _m("s8", "s8_pq16"),
    "bm25+onnx8-pq16+rescore200": _m("onnx8", "pq16", 200, LowMemHybrid),
    "bm25+rules+onnx8-pq16+rescore200": _m("onnx8", "pq16", 200, LowMemHybrid, use_rules=True),
    "bm25+static8-pq16": _m("s8", "s8_pq16", 0, LowMemHybrid),
}
LOWMEM_SYMBOLIC = {"bm25+rules+onnx8-pq16+rescore200"}

if __name__ == "__main__":
    if sys.argv[1] == "build":
        print(json.dumps(build(sys.argv[2]), indent=1))
