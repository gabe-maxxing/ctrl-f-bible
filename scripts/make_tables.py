"""Generate LaTeX tables for the paper straight from results/*.json (no hand-copied numbers)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)
S = json.load(open(ROOT / "results" / "summary.json"))
R = {(r["dataset"], r["method"], r["budget_gib"]): r for r in S["rows"]}
esc = lambda s: s.replace("_", r"\_").replace("+", r"{+}")


def bible():
    ms = ["exact", "bm25", "bm25+auto-hint", "dense-f32", "tv4", "tv3", "tv2", "bin1", "bin1+rescore1000",
          "tv2+rescore50", "hybrid-bm25-dense", "rules", "bm25+rules", "bm25+rules+dense", "bm25+rules+tv4"]
    L = [r"\begin{tabular}{lcccccrr}", r"\toprule",
         r"Method & hit@10 [95\% CI] & Literal & Paraphr. & Relational & p95 ms & Peak MiB & SSD MiB \\", r"\midrule"]
    for m in ms:
        r = R[("bible", m, 4.0)]
        b = r["by_type"]
        L.append(f"{esc(m)} & {r['quality']:.2f} [{r['quality_ci95'][0]:.2f}, {r['quality_ci95'][1]:.2f}] & "
                 f"{b['literal']['quality']:.2f} & {b['paraphrase']['quality']:.2f} & {b['relational']['quality']:.2f} & "
                 f"{r['p95_ms']:.1f} & {r['peak_cgroup_mib']:.0f} & {r['ssd_mib']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "bible.tex").write_text("\n".join(L))


def beir():
    ms = ["exact", "bm25", "bm25+auto-hint", "dense-f32", "tv4", "tv2", "bin1", "bin1+rescore200", "tv2+rescore50", "hybrid-bm25-dense"]
    dss = ["scifact", "nfcorpus", "fiqa"]
    L = [r"\begin{tabular}{l" + "cc" * len(dss) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{d}}}" for d in dss) + r" \\",
         "Method" + " & R@10 & Peak MiB" * len(dss) + r" \\", r"\midrule"]
    for m in ms:
        cells = []
        for d in dss:
            r = R[(d, m, 4.0)]
            cells.append(f"{r['quality']:.3f} & {r['peak_cgroup_mib']:.0f}")
        L.append(f"{esc(m)} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "beir.tex").write_text("\n".join(L))


def overlap():
    O = json.load(open(ROOT / "results" / "failure_overlap.json"))
    pairs = ["dense-f32 | tv4", "dense-f32 | tv2", "bin1 | dense-f32", "bm25 | dense-f32", "bm25 | tv4"]
    names = {"dense-f32 | tv4": "float32 vs 4-bit", "dense-f32 | tv2": "float32 vs 2-bit", "bin1 | dense-f32": "float32 vs 1-bit",
             "bm25 | dense-f32": "BM25 vs float32", "bm25 | tv4": "BM25 vs 4-bit"}
    dss = ["bible", "scifact", "nfcorpus", "fiqa"]
    L = [r"\begin{tabular}{l" + "c" * len(dss) + "}", r"\toprule", "Pair & " + " & ".join(dss) + r" \\", r"\midrule"]
    for p in pairs:
        L.append(names[p] + " & " + " & ".join(f"{O[d]['pairs'][p]['jaccard']:.2f}" for d in dss) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "overlap.tex").write_text("\n".join(L))


def scaling():
    rs = [json.loads(l) for l in open(ROOT / "results" / "scaling.jsonl")]
    L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"N & Representation / mode & Index GB & Cap & Peak MiB & p50 ms \\", r"\midrule"]
    keep = ["bin1/stream/popcnt", "bin1/ram/popcnt", "sq4/stream/portable", "sq4/ram/portable", "f32/stream/portable", "f32/ram/portable", "tv4", "tv2"]
    for N in ("1M", "10M"):
        for k in keep:
            for gib in (1.0, 4.0):
                r = next((x for x in rs if x["tag"] == f"{N}/{k}" and x["budget_gib"] == gib), None)
                if not r:
                    continue
                idx = r.get("index_bytes")
                if idx is None:
                    n = 1_000_000 if N == "1M" else 10_000_000
                    fn = {"bin1": "bin1.codes", "sq4": "sq4.codes", "f32": "f32.vec"}.get(k.split("/")[0])
                    p = ROOT / "scaling" / (f"{N}/{fn}" if fn else f"{k}_{n}.tv")
                    idx = p.stat().st_size
                lat = f"{r['p50_s'] * 1e3:.1f}" if r["status"] == "ok" else r"\textbf{" + r["status"].upper() + "}"
                L.append(f"{N} & {k.replace('/', ' / ')} & {idx / 1e9:.2f} & {gib:g} GiB & {r['peak_cgroup_bytes'] / 2**20:.0f} & {lat} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "scaling.tex").write_text("\n".join(L))


def kernels():
    rs = [json.loads(l) for l in open(ROOT / "results" / "scaling.jsonl")]
    L = [r"\begin{tabular}{llrrr}", r"\toprule", r"N & Mode & portable & POPCNT & AVX-512 \\", r"\midrule"]
    for N in ("1M", "10M"):
        for mode in ("stream", "ram"):
            vals = []
            for k in ("portable", "popcnt", "avx512"):
                r = next(x for x in rs if x["tag"] == f"{N}/bin1/{mode}/{k}" and x["budget_gib"] == 4.0)
                vals.append(f"{r['p50_s'] * 1e3:.1f}")
            L.append(f"{N} & {mode} & " + " & ".join(vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (T / "kernels.tex").write_text("\n".join(L))


if __name__ == "__main__":
    bible(); beir(); overlap(); scaling(); kernels()
    print(sorted(p.name for p in T.iterdir()))
