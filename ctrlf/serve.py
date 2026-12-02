"""Serve one method on one dataset and write per-query results. Meant to run inside a memory cgroup.

usage: python -m ctrlf.serve <dataset> <method> <out.jsonl> [reps]
Protocol: load index (timed) -> 10 warm-up queries -> `reps` passes over all queries, one at a time,
single thread. Latency includes query encoding, rule engine and rescoring.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
    os.environ[v] = "1" if v != "TOKENIZERS_PARALLELISM" else "false"

from .build import ROOT  # noqa: E402
from .data import load  # noqa: E402
from .methods import METHODS, BM25Oracle  # noqa: E402
from .lowmem import LOWMEM_METHODS  # noqa: E402
METHODS.update(LOWMEM_METHODS)

WARMUP = 10


def main(ds_name, method, out, reps=3):
    ds = load(ds_name)
    idx = ROOT / "indexes" / ("bible" if ds_name.startswith("bible") else ds_name)
    doc_ids = json.load(open(idx / "doc_ids.json"))
    if method == "bm25-oracle-hint":
        for line in open(ROOT / "bible" / "pilot.jsonl"):
            o = json.loads(line)
            BM25Oracle.hints[o["query"]] = o.get("oracle_hint", "")
    t0 = time.perf_counter()
    m = METHODS[method](idx)
    m.load()
    load_s = time.perf_counter() - t0
    qids = list(ds.queries)
    first = None
    for q in qids[:WARMUP]:
        t = time.perf_counter(); m.search(ds.queries[q])
        first = first if first is not None else time.perf_counter() - t
    lat = {q: [] for q in qids}
    res = {}
    extra = {}
    for _ in range(reps):
        for q in qids:
            t = time.perf_counter()
            r = m.search(ds.queries[q])
            lat[q].append(time.perf_counter() - t)
            res[q] = r
            ex = {}
            if hasattr(m, "last_names"): ex["names"] = m.last_names
            if hasattr(m, "last_hint"): ex["hint"] = m.last_hint
            extra[q] = ex
    with open(out, "w") as f:
        for q in qids:
            f.write(json.dumps({"qid": q, "ranked": [doc_ids[d] for d, _ in res[q]],
                                "scores": [round(s, 5) for _, s in res[q]], "lat_s": lat[q], **extra[q]}) + "\n")
    meta = {"load_s": load_s, "first_query_s": first, "ru_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "ru_maxrss_children_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024}
    json.dump(meta, open(str(out) + ".meta.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 3)
