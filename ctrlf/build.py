"""Build every index for one dataset and record build time, peak RSS and SSD bytes.

usage: python -m ctrlf.build <dataset>
"""
from __future__ import annotations

import json
import os
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

from .data import ROOT, load

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TV_BITS = (2, 3, 4)
CALIB_SAMPLE = 2000
SEED = 13


def idx_dir(ds: str) -> Path:
    d = ROOT / "indexes" / ds
    d.mkdir(parents=True, exist_ok=True)
    return d


def _bytes(*paths: Path) -> int:
    return sum(p.stat().st_size for p in paths if p.exists())


def build(name: str) -> dict:
    ds = load(name)
    out = idx_dir(name)
    stats: dict = {"dataset": name, "n_docs": len(ds.doc_ids), "n_queries": len(ds.queries),
                   "model": MODEL, "threads_build": os.cpu_count()}
    json.dump(ds.doc_ids, open(out / "doc_ids.json", "w"))

    # 1. SQLite FTS5 (porter stemmer) -- lexical index lives on SSD
    t = time.perf_counter()
    db = out / "fts.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(text, tokenize='porter unicode61')")
    con.executemany("INSERT INTO docs(rowid, text) VALUES (?, ?)", ((i, t_) for i, t_ in enumerate(ds.texts)))
    con.execute("INSERT INTO docs(docs) VALUES('optimize')")
    con.commit(); con.close()
    stats["fts5"] = {"build_s": time.perf_counter() - t, "ssd_bytes": _bytes(db)}

    # 2. dense float32 embeddings (encoder cost is shared by every dense variant)
    from sentence_transformers import SentenceTransformer
    t = time.perf_counter()
    m = SentenceTransformer(MODEL, device="cpu")
    emb = m.encode(ds.texts, batch_size=64, normalize_embeddings=True,
                   convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    np.save(out / "emb_f32.npy", emb)
    stats["encode"] = {"build_s": time.perf_counter() - t, "dim": int(emb.shape[1])}
    stats["f32"] = {"build_s": 0.0, "ssd_bytes": _bytes(out / "emb_f32.npy")}

    # 3. turbovec low-bit indexes (TQ+ calibration on a fixed random sample)
    import turbovec
    rng = np.random.default_rng(SEED)
    sample = emb[rng.choice(len(emb), size=min(CALIB_SAMPLE, len(emb)), replace=False)]
    for b in TV_BITS:
        t = time.perf_counter()
        ix = turbovec.TurboQuantIndex(dim=emb.shape[1], bit_width=b)
        ix.calibrate(sample)
        ix.add(emb)
        p = out / f"tv{b}.tv"
        ix.write(str(p))
        stats[f"tv{b}"] = {"build_s": time.perf_counter() - t, "ssd_bytes": _bytes(p)}

    # 4. 1-bit sign codes (Hamming baseline)
    t = time.perf_counter()
    codes = np.packbits(emb > 0, axis=1)
    np.save(out / "bin1.npy", codes)
    stats["bin1"] = {"build_s": time.perf_counter() - t, "ssd_bytes": _bytes(out / "bin1.npy")}

    stats["peak_rss_build_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    stats["kb_bytes"] = _bytes(ROOT / "ctrlf" / "kb.pl") if name.startswith("bible") else 0
    json.dump(stats, open(out / "build_stats.json", "w"), indent=2)
    return stats


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2))
