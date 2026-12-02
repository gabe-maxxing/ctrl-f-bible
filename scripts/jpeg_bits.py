"""'JPEG for embeddings': transform + variance-based bit allocation + scalar quantization.

JPEG's trick is not the zip step but the quantization table: after a decorrelating transform (DCT),
important coefficients get many bits and unimportant ones few or none. Here:
  1. PCA rotation (the decorrelating transform, fit on the corpus),
  2. greedy reverse water-filling: each extra bit goes to the dimension with the largest remaining
     distortion (variance / 4^bits), within a total budget of B bytes per vector,
  3. per-dimension uniform scalar quantization over +-3 sigma, 0..8 bits (0 bits = dropped),
  4. asymmetric scoring: float query . reconstructed doc.
Compared at equal bytes with PQ (same corpora, same query embeddings), with and without float32
rescoring of the top 200. Quality only; memory = bytes/vector by construction.

usage: python scripts/jpeg_bits.py
"""
from __future__ import annotations

import heapq
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ctrlf.data import load  # noqa: E402
from ctrlf.encoders import OnnxMiniLM  # noqa: E402
from ctrlf.lowmem import topk  # noqa: E402
from ctrlf.metrics import hit_at_k, recall_at_k  # noqa: E402

BUDGETS = (4, 8, 16, 24, 48)


def allocate(var, total_bits, max_bits=8):
    bits = np.zeros(len(var), dtype=int)
    h = [(-v, i) for i, v in enumerate(var)]
    heapq.heapify(h)
    for _ in range(total_bits):
        while True:
            negd, i = heapq.heappop(h)
            if bits[i] < max_bits:
                break
        bits[i] += 1
        heapq.heappush(h, (negd / 4.0, i))
    return bits


def quantize(Z, bits, sd):
    R = np.zeros_like(Z)
    for j in np.nonzero(bits)[0]:
        L = 2 ** bits[j]
        lo, hi = -3 * sd[j], 3 * sd[j]
        step = (hi - lo) / L
        q = np.clip(np.floor((Z[:, j] - lo) / step), 0, L - 1)
        R[:, j] = lo + (q + 0.5) * step
    return R


def pq_scores(cb, codes, q):
    M = cb.shape[0]
    lut = np.einsum("mkd,md->mk", cb, q.reshape(M, -1)).ravel()
    return lut[codes.astype(np.int32) + (np.arange(M) * 256)].sum(1)


def evaluate(ds_name, enc):
    D = load(ds_name)
    idx = ROOT / "indexes" / ("bible" if ds_name.startswith("bible") else ds_name)
    E = np.load(idx / "emb_f32.npy")
    ids = np.array(json.load(open(idx / "doc_ids.json")))
    qids = list(D.queries)
    Q = np.stack([enc.encode(D.queries[q]) for q in qids])
    bible = ds_name.startswith("bible")

    def metric(q, ranked):
        rk = list(ids[ranked])
        return hit_at_k(rk, D.qrels[q], D.need_all.get(q)) if bible else recall_at_k(rk, D.qrels[q])

    def run(score_fn, rescore=0):
        vals = []
        for qi, q in enumerate(qids):
            s = score_fn(Q[qi])
            if rescore:
                cand = topk(s, rescore)
                r = E[cand] @ Q[qi]
                ranked = cand[np.argsort(-r, kind="stable")[:10]]
            else:
                ranked = topk(s, 10)
            vals.append(metric(q, ranked))
        return float(np.mean(vals))

    mu = E.mean(0)
    _, S, Vt = np.linalg.svd(E - mu, full_matrices=False)
    Z = (E - mu) @ Vt.T
    var, sd = Z.var(0), Z.std(0)
    out = {"dataset": ds_name, "float32": run(lambda q: E @ q)}
    lm = idx / "lowmem"
    for B in BUDGETS:
        bits = allocate(var, B * 8)
        R = quantize(Z, bits, sd)
        jf = lambda q, R=R: R @ (Vt @ q)       # noqa: E731  (mu term is constant per query)
        row = {"bytes": B, "dims_kept": int((bits > 0).sum()), "max_bits": int(bits.max()),
               "jpeg": run(jf), "jpeg+r200": run(jf, 200)}
        p = lm / f"pq{B}_codes.npy"
        if p.exists():
            cb, codes = np.load(lm / f"pq{B}_cb.npy"), np.load(p)
            pf = lambda q, cb=cb, codes=codes: pq_scores(cb, codes, q)   # noqa: E731
            row.update({"pq": run(pf), "pq+r200": run(pf, 200)})
        out[f"B{B}"] = row
        print(ds_name, row, flush=True)
    return out


if __name__ == "__main__":
    enc = OnnxMiniLM("qint8_avx512")
    res = [evaluate(d, enc) for d in ("bible", "scifact", "nfcorpus", "fiqa")]
    json.dump(res, open(ROOT / "results" / "jpeg_bits.json", "w"), indent=1)
