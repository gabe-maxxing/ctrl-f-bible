"""Figures for the paper/blog from results/summary.json (+ results/scaling.jsonl if present)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

FAMILY = {"lexical": ("#4C6EF5", ["exact", "bm25", "bm25+auto-hint", "bm25-oracle-hint"]),
          "dense": ("#E8590C", ["dense-f32", "dense-f32-mmap", "tv4", "tv3", "tv2", "bin1"]),
          "rescore": ("#F59F00", ["tv4+rescore50", "tv2+rescore50", "tv2+rescore200", "bin1+rescore50", "bin1+rescore200", "bin1+rescore1000"]),
          "hybrid": ("#2B8A3E", ["hybrid-bm25-dense", "rules", "bm25+rules", "bm25+rules+dense", "bm25+rules+tv4"])}
COLOR = {m: c for c, ms in FAMILY.values() for m in ms}
LABEL_ALWAYS = {"exact", "bm25", "bin1", "rules"}


def pareto_plot(S, ds, gib, xkey, xlabel, fname, logx=True):
    rows = [r for r in S["rows"] if r["dataset"] == ds and r["budget_gib"] == gib and r["status"] == "ok" and r["method"] != "bm25-oracle-hint"]
    if not rows:
        return
    front = set(S["pareto"][f"{ds}@{gib}GiB"]["quality_vs_peakmem" if xkey == "peak_cgroup_mib" else "quality_vs_p95_vs_peakmem"])
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for r in rows:
        ci = r["quality_ci95"]
        ax.errorbar(r[xkey], r["quality"], yerr=[[r["quality"] - ci[0]], [ci[1] - r["quality"]]], fmt="o",
                    color=COLOR.get(r["method"], "gray"), ms=6 if r["method"] in front else 4,
                    mec="black" if r["method"] in front else "none", elinewidth=0.6, alpha=0.9, capsize=0)
        if r["method"] in LABEL_ALWAYS or r["method"] in front:
            ax.annotate(r["method"], (r[xkey], r["quality"]), fontsize=6.5, xytext=(4, 2), textcoords="offset points")
    pts = sorted([r for r in rows if r["method"] in front], key=lambda r: r[xkey])
    ax.step([p[xkey] for p in pts], [p["quality"] for p in pts], where="post", color="black", lw=0.7, alpha=0.5)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(rows[0]["metric"] + " (95% CI)")
    ax.set_title(f"{ds} — {gib:g} GiB cap", fontsize=9)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, (c, _) in FAMILY.items()]
    ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


def by_type(S):
    rows = {r["method"]: r for r in S["rows"] if r["dataset"] == "bible" and r["budget_gib"] == 4.0 and r["status"] == "ok"}
    ms = ["exact", "bm25", "bm25+auto-hint", "dense-f32", "tv4", "tv2", "bin1", "rules", "bm25+rules", "hybrid-bm25-dense", "bm25+rules+tv4"]
    ms = [m for m in ms if m in rows]
    types = ["literal", "paraphrase", "relational"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    w = 0.8 / len(types)
    cols = {"literal": "#495057", "paraphrase": "#E8590C", "relational": "#2B8A3E"}
    for i, t in enumerate(types):
        ys = [rows[m]["by_type"][t]["quality"] for m in ms]
        ax.bar([j + (i - 1) * w for j in range(len(ms))], ys, w, label=t, color=cols[t])
    ax.set_xticks(range(len(ms)), ms, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("hit@10 (n=20 per type)")
    ax.set_ylim(0, 1.2)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
    ax.set_title("Bible: who wins depends on how the question is asked", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "bible_by_type.png", dpi=200)
    plt.close(fig)


def memory_breakdown(S):
    rows = [r for r in S["rows"] if r["budget_gib"] == 4.0 and r["status"] == "ok" and r["method"] in ("bm25", "rules", "dense-f32", "tv4", "bin1")]
    dss = [d for d in ("bible", "scifact", "nfcorpus", "fiqa") if any(r["dataset"] == d for r in rows)]
    ms = ["bm25", "rules", "bin1", "tv4", "dense-f32"]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        ys = [next((r["peak_cgroup_mib"] for r in rows if r["dataset"] == d and r["method"] == m), 0) for d in dss]
        ax.bar([j + (i - 2) * w for j in range(len(dss))], ys, w, label=m, color=COLOR.get(m))
    ax.set_xticks(range(len(dss)), dss)
    ax.set_ylabel("peak cgroup memory (MiB)")
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper left")
    ax.set_title("Peak memory incl. page cache: the encoder, not the index, sets the floor", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "memory_breakdown.png", dpi=200)
    plt.close(fig)


def scaling():
    p = ROOT / "results" / "scaling.jsonl"
    if not p.exists():
        return
    rs = [json.loads(l) for l in open(p)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for r in rs:
        if r.get("status") != "ok":
            continue
        lab = f"{r['kind']}/{r['mode']}/{r.get('kernel','')}"
        axs[0].scatter(r["n"], r["p50_s"] * 1e3, s=14, label=lab)
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("vectors (768-d)"); axs[0].set_ylabel("p50 scan latency (ms)")
    axs[0].legend(fontsize=5.5, frameon=False)
    ks = [r for r in rs if r.get("kind") == "bin1" and r.get("status") == "ok" and r["n"] == max(x["n"] for x in rs if x.get("kind") == "bin1")]
    axs[1].bar([f"{r['mode']}\n{r['kernel']}" for r in ks], [r["gb_per_s_mean"] for r in ks], color="#4C6EF5")
    axs[1].set_ylabel("effective scan GB/s"); axs[1].set_title("1-bit kernels", fontsize=8)
    axs[1].tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "scaling.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    S = json.load(open(ROOT / "results" / "summary.json"))
    for ds in ("bible", "scifact", "nfcorpus", "fiqa"):
        pareto_plot(S, ds, 4.0, "peak_cgroup_mib", "peak memory incl. page cache (MiB, log)", f"pareto_mem_{ds}.png")
        pareto_plot(S, ds, 4.0, "p95_ms", "p95 latency per query (ms, log)", f"pareto_lat_{ds}.png")
    by_type(S)
    memory_breakdown(S)
    scaling()
    print(sorted(p.name for p in FIG.iterdir()))
