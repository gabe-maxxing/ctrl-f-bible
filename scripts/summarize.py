"""Turn raw per-query runs into summary tables, Pareto fronts and failure-overlap analysis.

usage: python scripts/summarize.py
writes results/summary.json, results/summary.md, results/failure_overlap.json
"""
from __future__ import annotations

import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ctrlf.data import load  # noqa: E402
from ctrlf.metrics import bootstrap_ci, hit_at_k, mrr, ndcg_at_k, paired_bootstrap, recall_at_k  # noqa: E402

INDEX_FILES = {
    "exact": ["fts5"], "bm25": ["fts5"], "bm25-oracle-hint": ["fts5"],
    "dense-f32": ["f32"], "dense-f32-mmap": ["f32"],
    "tv4": ["tv4"], "tv3": ["tv3"], "tv2": ["tv2"], "bin1": ["bin1"],
    "tv4+rescore50": ["tv4", "f32"], "tv2+rescore50": ["tv2", "f32"], "tv2+rescore200": ["tv2", "f32"],
    "bin1+rescore50": ["bin1", "f32"], "bin1+rescore200": ["bin1", "f32"], "bin1+rescore1000": ["bin1", "f32"],
    "hybrid-bm25-dense": ["fts5", "f32"], "bm25+auto-hint": ["fts5", "f32"],
    "rules": ["fts5", "kb"], "bm25+rules": ["fts5", "kb"], "bm25+rules+dense": ["fts5", "kb", "f32"],
    "bm25+rules+tv4": ["fts5", "kb", "tv4"],
}
DENSE_PARTS = {"f32", "tv4", "tv3", "tv2", "bin1"}


def lowmem_parts(method):
    """Index files read by the low-memory (Python lowmem / Rust) methods."""
    m = method.replace("rust:", "")
    parts = []
    if "bm25" in m:
        parts.append("fts5")
    if "rules" in m:
        parts.append("kb")
    import re
    for tok in re.split(r"[+-]", m):
        if re.fullmatch(r"o?pq\d+|pca\d+b1", tok):
            parts.append("lm:" + tok)
        if tok == "f32" and not m.startswith("static"):
            parts.append("f32")
    if m.startswith("static32") or "static32" in m:
        parts.append("lm:s32_" + ("pq16" if "pq16" in m else "f32"))
    if "static8" in m:
        parts.append("lm:s8_" + ("pq16" if "pq16" in m else "f32"))
    if "rescore" in m or re.search(r"\+r\d+", m):
        parts.append("f32" if "static" not in m else "lm:" + ("s32" if "32" in m else "s8") + "_f32")
    return parts


def costs(method, bs, lm=None):
    ssd = build = 0.0
    parts = INDEX_FILES.get(method) or lowmem_parts(method)
    for p in parts:
        if p == "kb":
            ssd += bs.get("kb_bytes", 0)
            continue
        if p.startswith("lm:"):
            st = (lm or {}).get(p[3:], {})
            ssd += st.get("ssd_bytes", 0); build += st.get("build_s", 0)
            continue
        ssd += bs[p]["ssd_bytes"]
        build += bs[p]["build_s"]
    if any(p in DENSE_PARTS for p in parts):
        build += bs["encode"]["build_s"]
    return ssd, build


def pareto(points, keys_max, keys_min):
    front = []
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            ge = all(q[k] >= p[k] for k in keys_max) and all(q[k] <= p[k] for k in keys_min)
            gt = any(q[k] > p[k] for k in keys_max) or any(q[k] < p[k] for k in keys_min)
            if ge and gt:
                dominated = True
                break
        if not dominated:
            front.append(p["method"])
    return front


def main():
    runs = [json.loads(l) for l in open(ROOT / "results" / "runs.jsonl")]
    latest = {}
    for r in runs:                                   # last run of each (ds, method, budget) wins
        latest[(r["dataset"], r["method"], r["budget_gib"])] = r
    datasets = {}
    rows = []
    perq_all = collections.defaultdict(dict)        # (ds, budget) -> method -> {qid: score}
    for (ds, method, gib), r in sorted(latest.items()):
        if ds.startswith("syn"):
            continue                     # synthetic scaling runs are summarised separately (cost only)
        if ds not in datasets:
            datasets[ds] = load(ds)
        D = datasets[ds]
        bs = json.load(open(ROOT / "indexes" / ("bible" if ds.startswith("bible") else ds) / "build_stats.json"))
        lmp = ROOT / "indexes" / ("bible" if ds.startswith("bible") else ds) / "lowmem" / "build_stats.json"
        ssd, build = costs(method, bs, json.load(open(lmp)) if lmp.exists() else None)
        row = {"dataset": ds, "method": method, "budget_gib": gib, "status": r["status"],
               "peak_cgroup_mib": r["peak_cgroup_bytes"] / 2**20, "peak_cgroup_gb": r["peak_cgroup_bytes"] / 1e9,
               "ssd_mib": ssd / 2**20, "build_s": build, "load_s": r.get("load_s"),
               "rss_mib": (r.get("ru_maxrss_bytes", 0) + r.get("ru_maxrss_children_bytes", 0)) / 2**20 if r.get("ru_maxrss_bytes") else None,
               "n_queries": len(D.queries), "n_qrels": sum(len(v) for v in D.qrels.values())}
        if r["status"] == "ok":
            per = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "results" / "runs" / ds / f"{method}@{gib}GiB.jsonl")}
            bible = ds.startswith("bible")
            prim, nd, rc, mr, lat, empty = {}, [], [], [], [], 0
            for q, o in per.items():
                rk = o["ranked"]
                rel = D.qrels[q]
                h = hit_at_k(rk, rel, D.need_all.get(q))
                r10 = recall_at_k(rk, rel)
                prim[q] = h if bible else r10
                rc.append(r10); nd.append(ndcg_at_k(rk, rel)); mr.append(mrr(rk, rel))
                lat.extend(o["lat_s"][1:] if len(o["lat_s"]) > 1 else o["lat_s"])
                empty += not rk
            vals = np.array([prim[q] for q in D.queries])
            row.update({
                "metric": "hit@10" if bible else "recall@10",
                "quality": float(vals.mean()), "quality_ci95": bootstrap_ci(vals),
                "recall@10": float(np.mean(rc)), "ndcg@10": float(np.mean(nd)), "mrr@10": float(np.mean(mr)),
                "p50_ms": float(np.percentile(lat, 50) * 1e3), "p95_ms": float(np.percentile(lat, 95) * 1e3),
                "empty_results": empty,
            })
            by = collections.defaultdict(list)
            for q in D.queries:
                by[D.qtype[q]].append(prim[q])
            row["by_type"] = {t: {"n": len(v), "quality": float(np.mean(v)), "ci95": bootstrap_ci(v)} for t, v in by.items()}
            perq_all[(ds, gib)][method] = prim
        rows.append(row)

    # paired difference vs BM25 and Pareto fronts per (dataset, budget)
    fronts = {}
    for (ds, gib), per in perq_all.items():
        base = per.get("bm25")
        for row in rows:
            if row["dataset"] == ds and row["budget_gib"] == gib and row["status"] == "ok" and base and row["method"] != "bm25":
                qs = list(base)
                row["delta_vs_bm25"] = float(np.mean([per[row["method"]][q] - base[q] for q in qs]))
                row["delta_vs_bm25_ci95"] = paired_bootstrap([per[row["method"]][q] for q in qs], [base[q] for q in qs])
        pts = [r for r in rows if r["dataset"] == ds and r["budget_gib"] == gib and r["status"] == "ok"
               and r["method"] not in ("bm25-oracle-hint",)]
        fronts[f"{ds}@{gib}GiB"] = {
            "quality_vs_p95_vs_peakmem": pareto(pts, ["quality"], ["p95_ms", "peak_cgroup_mib"]),
            "quality_vs_peakmem": pareto(pts, ["quality"], ["peak_cgroup_mib"]),
            "quality_vs_ssd": pareto(pts, ["quality"], ["ssd_mib"]),
        }

    # failure overlap: which queries does each method miss (score 0) -- do methods lose the same ones?
    overlap = {}
    for (ds, gib), per in perq_all.items():
        if gib != 4.0:
            continue
        miss = {m: {q for q, v in s.items() if v == 0} for m, s in per.items()}
        pairs = {}
        for a, b in itertools.combinations(sorted(miss), 2):
            A, B = miss[a], miss[b]
            pairs[f"{a} | {b}"] = {"miss_a": len(A), "miss_b": len(B), "both": len(A & B),
                                   "jaccard": len(A & B) / len(A | B) if A | B else 1.0}
        overlap[ds] = {"misses": {m: sorted(v) for m, v in miss.items()}, "pairs": pairs}

    json.dump({"rows": rows, "pareto": fronts}, open(ROOT / "results" / "summary.json", "w"), indent=1)
    json.dump(overlap, open(ROOT / "results" / "failure_overlap.json", "w"), indent=1)

    # markdown
    md = ["# Results summary (generated by scripts/summarize.py — do not edit by hand)\n"]
    for ds in sorted({r["dataset"] for r in rows}):
        for gib in sorted({r["budget_gib"] for r in rows if r["dataset"] == ds}):
            sub = [r for r in rows if r["dataset"] == ds and r["budget_gib"] == gib]
            metric = next((r["metric"] for r in sub if "metric" in r), "quality")
            md.append(f"\n## {ds} — budget {gib:g} GiB ({gib * 2**30 / 1e9:.2f} GB)\n")
            md.append(f"| method | status | {metric} [95% CI] | Δ vs BM25 [95% CI] | nDCG@10 | p95 ms | peak MiB (cgroup) | SSD MiB | build s |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            for r in sorted(sub, key=lambda r: -r.get("quality", -1)):
                if r["status"] != "ok":
                    md.append(f"| {r['method']} | **{r['status']}** | – | – | – | – | {r['peak_cgroup_mib']:.0f} | {r['ssd_mib']:.1f} | {r['build_s']:.1f} |")
                    continue
                ci = r["quality_ci95"]
                d = f"{r['delta_vs_bm25']:+.3f} [{r['delta_vs_bm25_ci95'][0]:+.3f}, {r['delta_vs_bm25_ci95'][1]:+.3f}]" if "delta_vs_bm25" in r else "–"
                md.append(f"| {r['method']} | ok | {r['quality']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {d} | {r['ndcg@10']:.3f} | {r['p95_ms']:.1f} | {r['peak_cgroup_mib']:.0f} | {r['ssd_mib']:.1f} | {r['build_s']:.1f} |")
            f = fronts.get(f"{ds}@{gib}GiB")
            if f:
                md.append(f"\nPareto (quality↑, p95↓, peak↓): {', '.join(f['quality_vs_p95_vs_peakmem'])}")
            types = sorted({t for r in sub if r.get("by_type") for t in r["by_type"]})
            if len(types) > 1:
                md.append(f"\n| method | " + " | ".join(f"{t} (n={next(r['by_type'][t]['n'] for r in sub if r.get('by_type'))})" for t in types) + " |")
                md.append("|---|" + "---|" * len(types))
                for r in sorted(sub, key=lambda r: -r.get("quality", -1)):
                    if r.get("by_type"):
                        md.append(f"| {r['method']} | " + " | ".join(f"{r['by_type'][t]['quality']:.2f}" for t in types) + " |")
    (ROOT / "results" / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
