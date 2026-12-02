"""Document-side SPLADE expansion -> a second FTS5 index. Queries stay plain BM25 (no model at query time).

At build time each passage is encoded by a SPLADE document model; its top weighted vocabulary terms
(whole words only, no '##' pieces, no stop-words, not already in the passage) are appended to the
passage text, repeated 1-3x by weight. The serving side is the unchanged 9 MiB Rust BM25.

usage: python scripts/splade_expand.py <dataset> [top_terms]
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ctrlf.data import load  # noqa: E402
from ctrlf.methods import STOP  # noqa: E402

MODEL = "naver/efficient-splade-VI-BT-large-doc"


def main(name, top=40):
    import torch
    from sentence_transformers import SparseEncoder
    torch.set_num_threads(1)
    ds = load(name)
    idx = ROOT / "indexes" / ("bible" if name.startswith("bible") else name)
    m = SparseEncoder(MODEL, device="cpu")
    t = time.perf_counter()
    added = []
    bs = 16
    for s in range(0, len(ds.texts), bs):
        batch = ds.texts[s:s + bs]
        emb = m.encode_document(batch, batch_size=bs, convert_to_tensor=True, show_progress_bar=False)
        for text, dec in zip(batch, m.decode(emb, top_k=top * 2)):
            have = set(re.findall(r"[a-z0-9]+", text.lower()))
            extra = []
            for tok, w in dec:
                if tok.startswith("##") or not tok.isalpha() or tok in STOP or len(tok) < 3 or tok in have:
                    continue
                extra.extend([tok] * min(3, max(1, int(round(w)))))
                if len(set(extra)) >= top:
                    break
            added.append(" ".join(extra))
    build_s = time.perf_counter() - t
    db = idx / "fts_splade.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("CREATE VIRTUAL TABLE docs USING fts5(text, tokenize='porter unicode61')")
    con.executemany("INSERT INTO docs(rowid, text) VALUES (?, ?)", ((i, t_ + " " + a) for i, (t_, a) in enumerate(zip(ds.texts, added))))
    con.execute("INSERT INTO docs(docs) VALUES('optimize')")
    con.commit(); con.close()
    st = {"model": MODEL, "top_terms": top, "build_s": build_s, "ssd_bytes": db.stat().st_size,
          "example": {"doc": ds.doc_ids[0], "added": added[0][:300]}}
    json.dump(st, open(idx / "splade_build_stats.json", "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)
