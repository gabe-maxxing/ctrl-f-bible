"""Tables for the 'going below the paper' section, generated from results/ (no hand-copied numbers)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "paper" / "tables"
S = json.load(open(ROOT / "results" / "summary.json"))
esc = lambda s: s.replace("_", r"\_").replace("+", r"{+}")  # noqa: E731
CAPS = [2.0 ** -k for k in range(0, 6)] + [0.5859375, 0.25, 0.125, 0.09765625, 0.0625, 0.046875, 4.0]


def by(ds, m):
    return [r for r in S["rows"] if r["dataset"] == ds and r["method"] == m]


def lowest_ok(ds, m):
    rs = by(ds, m)
    ok = [r for r in rs if r["status"] == "ok"]
    if not ok:
        return None, None
    lo = min(ok, key=lambda r: r["budget_gib"])
    fails = [r["budget_gib"] for r in rs if r["status"] != "ok" and r["budget_gib"] < lo["budget_gib"] * 4]
    return lo, (max(fails) if fails else None)


ROWS = [("dense-f32", "PyTorch MiniLM, float32 in RAM (yesterday)"),
        ("bm25+rules+tv4", "BM25 + rules + 4-bit (yesterday's best, Bible)"),
        ("hybrid-bm25-dense", "BM25 + float32 dense (yesterday)"),
        ("onnx8-f32", "int8 ONNX encoder, float32 index (Python)"),
        ("rust:bm25", "Rust BM25 only"),
        ("rust:pq48", "Rust, PQ 48 B"),
        ("rust:pq16+r200", "Rust, PQ 16 B + rescore 200"),
        ("rust:pq48+r200", "Rust, PQ 48 B + rescore 200"),
        ("rust:c8x48x500", "Rust cascade 8 B$\\to$48 B$\\to$f32"),
        ("rust:bm25+pq16+r200", "Rust BM25 + PQ16 + rescore"),
        ("rust:bm25+rules+pq16+r200", "Rust BM25 + Prolog + PQ16 + rescore"),
        ("rust:bm25x", "Rust BM25 on SPLADE-expanded docs"),
        ("rust:bm25x+pq16+r200", "Rust SPLADE-BM25 + PQ16 + rescore")]


def lowmem():
    dss = ["bible", "scifact", "nfcorpus", "fiqa"]
    L = [r"\begin{tabular}{l" + "rr" * len(dss) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{d}}}" for d in dss) + r" \\",
         "Configuration" + " & qual. & cap" * len(dss) + r" \\", r"\midrule"]
    for m, label in ROWS:
        cells, any_ = [], False
        for d in dss:
            lo, _ = lowest_ok(d, m)
            if lo is None:
                cells.append("-- & --")
                continue
            any_ = True
            cap = lo["budget_gib"] * 1024
            cells.append(f"{lo['quality']:.3f} & {cap:.0f}")
        if any_:
            L.append(f"{label} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "lowmem.tex").write_text("\n".join(L))


def synthetic():
    runs = [json.loads(l) for l in open(ROOT / "results" / "runs.jsonl")]
    latest = {}
    for r in runs:
        if r["dataset"].startswith("syn"):
            latest[(r["dataset"], r["method"], r["budget_gib"])] = r
    L = [r"\begin{tabular}{llrrr}", r"\toprule", r"N & Method & 600 MiB & 256 MiB & 128 MiB \\", r"\midrule"]
    for ds in ("syn10M", "syn3M"):
        for m in sorted({k[1] for k in latest if k[0] == ds}):
            cells = []
            for g in (0.5859375, 0.25, 0.125):
                r = latest.get((ds, m, g))
                if not r:
                    cells.append("--"); continue
                if r["status"] != "ok":
                    cells.append(r"\textbf{OOM}"); continue
                p = [x for l in open(ROOT / "results" / "runs" / ds / f"{m}@{g}GiB.jsonl") for x in json.loads(l)["lat_s"]]
                p.sort()
                cells.append(f"{p[len(p) // 2] * 1e3:.0f} ms")
            L.append(f"{ds[3:]} & \\texttt{{{esc(m[5:])}}} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "synthetic.tex").write_text("\n".join(L))


def jpeg():
    J = json.load(open(ROOT / "results" / "jpeg_bits.json"))
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"Dataset & B/vec & PQ & JPEG-style & PQ+r200 & JPEG+r200 \\", r"\midrule"]
    for d in J:
        for B in (8, 16, 24, 48):
            r = d[f"B{B}"]
            L.append(f"{d['dataset']} & {B} & {r['pq']:.3f} & {r['jpeg']:.3f} & {r['pq+r200']:.3f} & {r['jpeg+r200']:.3f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (T / "jpeg.tex").write_text("\n".join(L))


if __name__ == "__main__":
    lowmem(); synthetic(); jpeg()
    print(sorted(p.name for p in T.iterdir()))
