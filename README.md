# I tried to Ctrl-F the Bible without holding the index in RAM

![What this project is, in one slide](docs/img/hero.png)

## What is this?

A **research project** with a [paper](paper/paper.pdf), code and every raw result.

1. **The problem.** Ctrl-F finds words, not meaning. Search "injured stranger" and you miss the Good Samaritan, because the Bible says "wounded… half dead". AI search fixes that, but it needs a lot of memory.
2. **The paper cut memory by 8×.** [TurboQuant](https://arxiv.org/abs/2504.19874) (via the [turbovec](https://github.com/RyanCodrai/turbovec) library) compresses AI vectors to 4 bits: ten million passages go from ~31 GB to ~4 GB. **I wanted to see if it could go further.**
3. **My ideas to go further.** Shrink to 2 bits (÷16) and 1 bit (÷32), then win the quality back by re-checking only the top hits with full precision read from SSD. Keep a word index on SSD instead of RAM. Add a tiny Prolog "logic brain" that knows Gideon is also called Jerubbaal. Mix everything. Hand-tune the hot loop in Rust.
4. **The rules.** Everything runs inside a **hard memory cap** (4 GiB and 1 GiB). The Linux kernel kills anything that goes over, and I count that as a result.

👉 **New here? Read [the 4-minute version for everyone](blog/for-everyone.md).** Engineer? [The technical write-up](blog/for-engineers.md).

## Day 2: going past the paper — the whole pipeline in 64 MiB

The paper cut memory by 8×. On day 2 I compressed **the AI model too**, used **product quantization** (my "batch numbers into one code" idea), and rewrote serving in **one Rust binary** (+ Prolog for rules).

| | smallest memory cap that works | Bible hit@10 |
|---|---|---|
| Day 1: PyTorch + float32 vectors | 600 MiB (killed at 256) | 0.65 |
| Day 1 best: BM25 + rules + 4-bit | 1 GiB tested | 0.77 |
| **Day 2: Rust + int8 model + PQ16 + SSD rescoring + rules** | **64 MiB** (killed at 48) | **0.77** |
| Day 2: + SPLADE-expanded word index | 64 MiB | 0.78 |
| Day 2: Rust BM25 only | **9 MiB** | 0.63 |

- Re-measured from a bash-only cgroup runner so shared libraries are charged too (`scripts/cg_run.sh`, `results/strict/`). Same caps, same scores.
- FiQA: Rust PQ48 + rescoring = 0.435 recall@10 in 64 MiB (the int8 model's ceiling; float32 PyTorch = 0.441).
- 10M synthetic vectors: codes **streamed from SSD** run under 128 MiB (8 B → 57 ms, 16 B → 93 ms per query); held in RAM they're killed.
- JPEG ideas: zipping PQ codes is useless (already 97–99.8% of max entropy); a JPEG-style **bit-allocation table** beats PQ by up to 19% on FiQA at equal bytes.

Full write-up: [blog part 3](blog/03-from-600mb-to-64mb.md) · paper section 5.

## Day 1 headline results (all measured, single machine, see paper for CIs)

**Could it go further than ÷8? Yes.** 1-bit codes (÷32) plus full-precision re-checking of the top 200–1000 hits from SSD match float32 within 0.003 recall@10 on SciFact, NFCorpus and FiQA, and tie it on the Bible. At 10M vectors, 2-bit fits a 4 GiB cap where the paper's 4-bit does not, and 1-bit streams under 1 GiB.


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
