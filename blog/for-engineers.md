# Retrieval inside a hard RAM cap: BM25 vs low-bit vectors vs Prolog, measured

*Gabriel Van Langenhove · Corvus · December 2026 · technical write-up of [the paper](../paper/paper.pdf)*

**TL;DR.** I charged the *entire* retrieval serving pipeline to a cgroup capped at 4 GiB or 1 GiB: Python, query encoder, SQLite, SWI-Prolog, and page cache faulted in from SSD. Then I compared 21 configurations on a 60-query KJV Bible set (literal / paraphrase / relational) and three BEIR sets. Findings: 4-bit TurboQuant is quality-neutral *and* fails on the same queries as float32. Lexical vs dense is where the miss sets diverge. Below ~60k docs the encoder sets the memory floor. At 10M × 768 a "~4 GB" 4-bit index is OOM-killed under 4 GiB.

## Setup

- **Corpora.** KJV in fixed 5-verse windows (6,704 passages). BEIR SciFact (5.2k), NFCorpus (3.6k, graded), FiQA (57.6k).
- **Bible queries.** 60 author-written, gold verses audited by script. Mean content-word overlap with gold: literal 1.00, paraphrase 0.20, relational ~0.3. Two queries need two evidence passages in the top-10.
- **Encoder.** `all-MiniLM-L6-v2` (384-d, cosine).
- **Methods.** SQLite `LIKE` (Ctrl-F); FTS5/BM25 with Porter stemming; BM25 + auto-hint (top-3 dense passages → 5 tf·idf terms appended, no labels); float32 brute force (RAM or mmap); turbovec 4/3/2-bit with TQ+ calibration; 1-bit sign codes with Hamming; low-bit shortlist + float32 rescoring from SSD (D = 50/200/1000); RRF (k = 60, depth 100); SWI-Prolog resolver over a 108-entity alias and kinship KB (rules / BM25+rules / +dense / +tv4).
- **Accounting.** Fresh process per run in a cgroup-v1 memory cgroup, swap off, `drop_caches` before each run. Peak = `memory.max_usage_in_bytes`, which includes page cache. OOM is an outcome. Latency: 1 thread, 10 warm-up queries, p95 over passes 2–3 of 3, encoder + rules + rescoring included. Bootstrap 95% CIs; paired bootstrap for Δ vs BM25. Parameters frozen before the test run, no tuning.
- **Hardware.** 2 vCPU Xeon @ 2.3 GHz (AVX-512, VPOPCNTDQ), 7.8 GB RAM.

## Results

**Bible hit@10, 4 GiB cap**

| method | all [95% CI] | literal | paraphrase | relational | peak MiB |
|---|---|---|---|---|---|
| exact (Ctrl-F) | 0.17 | 0.50 | 0.00 | 0.00 | 61 |
| BM25 | 0.63 [0.52, 0.75] | 1.00 | 0.25 | 0.65 | 56 |
| dense float32 | 0.65 [0.53, 0.77] | 0.75 | 0.65 | 0.55 | 608 |
| tv4 | 0.68 [0.57, 0.80] | 0.75 | 0.70 | 0.60 | 594 |
| bin1 | 0.47 [0.35, 0.58] | 0.60 | 0.40 | 0.40 | 591 |
| BM25 + rules | 0.67 [0.55, 0.78] | 0.95 | 0.25 | 0.80 | 65 |
| **BM25 + rules + tv4** | **0.77 [0.65, 0.87]** | 0.95 | 0.55 | 0.80 | 601 |

Best vs BM25: Δ +0.13, paired CI [+0.03, +0.25]. Dense variants (f32, 4/3/2-bit, rescoring) are statistically indistinguishable from each other. 1-bit without rescoring is significantly worse than BM25 (−0.17, CI [−0.30, −0.03]).

**BEIR recall@10.** 4-bit and 2-bit lose ≤ 0.007 vs float32 on all three sets; on FiQA 4-bit is nominally *above* float32 (0.447 vs 0.441, within CI). 1-bit loses 0.02–0.07 and comes back to within 0.003 with a 200–1000-deep float32 rescore from SSD. Dense beats BM25 on FiQA by +0.13 (CI [+0.10, +0.16]). BM25 beats dense on SciFact. Harness sanity check: float32 SciFact nDCG@10 = 0.648, BM25 = 0.685, in line with published numbers.

**Miss-set Jaccard (queries with score 0)**

| pair | bible | scifact | nfcorpus | fiqa |
|---|---|---|---|---|
| float32 vs 4-bit | 0.90 | 0.98 | 0.98 | 0.94 |
| float32 vs 2-bit | 0.79 | 0.86 | 0.94 | 0.88 |
| float32 vs 1-bit | 0.56 | 0.70 | 0.77 | 0.72 |
| BM25 vs float32 | 0.39 | 0.46 | 0.61 | 0.49 |

Quantisation changes *how much* you miss. Switching method changes *what* you miss. That's the argument for hybrids, quantified.

**Memory.** With the encoder loaded, every method peaks at ~590–625 MiB on the small sets. BM25 and rules peak at 48–65 MiB. The vector index itself is 0.2–10 MiB. On FiQA, float32 in RAM peaks at 957 MiB (93% of 1 GiB), 4-bit at 812, BM25 at 151. Quality was identical at 1 GiB and 4 GiB for every method.

**Scaling (synthetic, cost only).** 10M × 768 turbovec 4-bit (3.88 GB on disk) is OOM-killed under 4 GiB; 2-bit (1.96 GB) fits, p50 123 ms. 1-bit codes stream from SSD in 32 MiB windows under 1 GiB at p50 251–318 ms. Rust Hamming kernels: compiler POPCNT < portable < hand-written AVX-512 VPOPCNTDQ, all with identical result checksums. With 96 B records, per-vector reduction overhead kills the 512-bit win. RAM vs streaming differs ≤ ~20%.

## Caveats

The KB and the relational queries share an author, so the rules gain is optimistic. Also: one encoder, one machine, one repetition, n = 20 per Bible type. Peak includes reclaimable cache. Scaling vectors are Gaussian, so they say nothing about recall.

## Reproduce

```bash
pip install -r requirements.txt && apt-get install swi-prolog-nox
for d in bible scifact nfcorpus fiqa; do python -m ctrlf.build $d; done
sudo python scripts/run_matrix.py bible,bible-pilot,scifact,nfcorpus,fiqa all 4,1
python scripts/summarize.py && python scripts/make_tables.py && python scripts/plots.py
```

Every per-query ranking, latency and cgroup peak is in `results/`. → **github.com/gabe-maxxing/ctrl-f-bible**
