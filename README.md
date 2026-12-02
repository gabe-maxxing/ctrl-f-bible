# I tried to Ctrl-F the Bible without holding the index in RAM

> Ctrl-F finds the words you type. Type "injured stranger" and you miss the man who was "wounded… leaving him half dead".

This repo measures what retrieval methods **lose** and what they **cost** when the whole pipeline must fit in a hard memory cap: **4 GiB and 1 GiB, kernel-enforced with cgroups, page cache included, OOM kills recorded as results.**

📄 **[Paper (PDF)](paper/paper.pdf)** · 🧑‍💻 **[For engineers](blog/for-engineers.md)** · 🙋 **[For everyone](blog/for-everyone.md)** · ✍️ [Story](blog/01-ctrl-f-the-bible.md) · [The 4 GB that didn't fit](blog/02-the-4gb-that-didnt-fit.md) · 📊 **[All results](results/summary.md)**

## Headline results (all measured, single machine, see paper for CIs)

| | |
|---|---|
| **How you ask decides who wins** | BM25 hit@10 on Bible: literal **1.00**, paraphrase **0.25**. Dense float32: 0.75 / **0.65**. Rules on relational: **0.85** |
| **Ctrl-F is fragile** | Exact substring finds only 0.50 of *literal* quotes (punctuation) |
| **4-bit is nearly free** | ≤0.007 recall@10 loss vs float32 on SciFact, NFCorpus, FiQA |
| **…and loses the same queries** | Miss-set Jaccard float32 vs 4-bit: **0.90–0.98**. BM25 vs dense: **0.37–0.61** |
| **Best Bible method** | BM25 + Prolog rules + 4-bit vectors: **0.77** vs 0.63 BM25 (paired Δ +0.13, CI [+0.03, +0.25])* |
| **The model eats the RAM** | ~600 MiB peak with the encoder vs ~60 MiB for BM25/rules; index < 10 MiB |
| **Arithmetic ≠ serving cost** | 10M × 768 turbovec 4-bit (3.88 GB) is **OOM-killed under 4 GiB**; 2-bit fits; 1-bit streams from SSD under 1 GiB |
| **Hand-written AVX-512 lost** | Compiler POPCNT beat my AVX-512 VPOPCNTDQ kernel in every config (identical rankings) |
| **The opening query** | "someone helps an injured stranger lying by the road" is missed by **every** method |

\*Rules and queries were written by the same author → optimistic. Blind set = next step.

![Bible by query type](paper/figures/bible_by_type.png)
![Memory](paper/figures/memory_breakdown.png)

## What's compared
- **Lexical**: Ctrl-F (substring), SQLite FTS5/BM25 on SSD, BM25 + automatic hint from dense feedback, BM25 + oracle hint (pilot only)
- **Lossy dense** (`all-MiniLM-L6-v2`): float32 in RAM / mmap, turbovec 4/3/2-bit, 1-bit Hamming, low-bit shortlist + float32 rescoring from SSD
- **Symbolic–neural**: SWI-Prolog aliases + kinship/succession rules alone, with BM25, and fused with dense or 4-bit (RRF)
- **Scaling** (cost only): Rust streaming scans over 1M / 10M × 768 codes; three Hamming kernels

## Layout
```
ctrlf/        harness: data, build, methods, serve, metrics, Prolog KB + resolver
bible/        60 audited Bible queries (literal / paraphrase / relational) + pilot
scripts/      run_matrix (cgroup runner), summarize, plots, make_tables, scaling
rust/         ctrlf-scan: streaming scans over packed codes, 3 Hamming kernels
results/      runs.jsonl (every run, peaks, OOMs), runs/ (per-query rankings + latencies), summary.md
paper/        paper.tex / paper.pdf, figures, generated tables
blog/         two posts + LinkedIn post
docs/         RESEARCH_BRIEF.md, PROTOCOL.md, CODEX_TASKS.md
```

## Reproduce
See [`docs/PROTOCOL.md`](docs/PROTOCOL.md). Needs root for cgroup v1 + `drop_caches`.

## Limitations
One encoder, one 2-vCPU VM, one repetition, 60 author-written Bible queries (n=20 per type), hand-written KB, synthetic vectors in the scaling run. All listed in the paper. Next steps in [`docs/CODEX_TASKS.md`](docs/CODEX_TASKS.md).

Built by [Gabriel Van Langenhove](https://corvus.gent) · Corvus · agent commits by [@gabe-claude-maxxing](https://github.com/gabe-claude-maxxing)
