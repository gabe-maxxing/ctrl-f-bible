# Research brief — Ctrl-F the Bible without holding the index in RAM

**Author:** Gabriel Van Langenhove (Corvus) · **Status:** v0.1, measured on one 2-vCPU VM (Dec 2026)

## The problem in one line
Ctrl-F misses "injured stranger" when the text says "wounded him… half dead". Embeddings can bridge that gap, but a dense index wants RAM. When retrieval has to live inside a hard memory cap, what do you lose, which queries do you lose it on, and what does it cost to get it back?

## Research question
Which quality, latency and index cost do **lossy vector retrieval**, **SSD-backed lexical search** and **symbolic–neural hybrids** reach within **4 GiB and 1 GiB peak memory** (cgroup-enforced, page cache charged)? How does the trade-off shift between **literal**, **paraphrased** and **relational** questions?

We compare quality at equal budget and cost at comparable quality, show every point and the Pareto front, and leave a trade-off incomparable when there is no shared quality level. No universal winner is expected.

## Minimal contribution (with OCaml, Assembly and quantum deferred)
1. **A budget-enforced harness** that charges the whole serving pipeline — query encoder, rule engine, SQLite, page cache from SSD reads — to one memory cgroup, and records OOM as an outcome rather than a crash.
2. **A three-way query-type split** (literal / paraphrase / relational, 20 each) on the KJV Bible with audited gold verses, next to public BEIR sets (SciFact, NFCorpus, FiQA).
3. **Failure-overlap analysis**: do low-bit vectors, BM25 and rules lose the *same* queries? (Jaccard over per-query misses.)
4. **Recovery cost**: how much of the low-bit loss float32 rescoring from SSD wins back, and what it costs in latency and resident memory.
5. **A scaling run** (1M and 10M × 768-d) for cost only — no relevance claims at that scale.

The Assembly-level ablation (portable vs POPCNT vs hand-written AVX-512 VPOPCNTDQ Hamming kernel) turned out to be cheap enough to include; OCaml and Q# remain deferred (see `CODEX_TASKS.md`).

## Claim ledger
**H** = hypothesis, **P** = pilot observation, **M** = measured in this repo (`results/`), **A** = arithmetic.

| # | Statement | Status |
|---|---|---|
| 1 | BM25 finds literal Bible queries (1.00) and misses paraphrases (0.25) | M |
| 2 | A hand-given hint "Samaritan" puts Luke 10 on top | P in the original pilot; **not reproduced** (Luke 10 not in BM25 top-10; Luke 17 first) |
| 3 | An automatic dense-PRF hint helps paraphrases | M: 0.25 → 0.40 on Bible; +0.038 recall@10 on FiQA; still below plain dense |
| 4 | 4-bit turbovec loses little vs float32 | M: ≤0.007 recall@10 on BEIR; within CI on Bible |
| 5 | Low-bit and lexical methods fail on different queries | M: Jaccard 0.90–0.98 (f32 vs 4-bit) vs 0.37–0.61 (BM25 vs dense) |
| 6 | Rules + BM25 recover relational queries both baselines miss | M, optimistic: relational 0.80 vs 0.65 BM25 / 0.55 dense; author-written KB |
| 7 | The encoder, not the index, sets the memory floor at ≤57k docs | M: ~600 MiB vs ~60 MiB |
| 8 | 10M × 768 float32 ≈ 30.7 GB, 4-bit ≈ 3.84 GB raw | A; measured: 4-bit index 3.88 GB is OOM-killed under 4 GiB, 2-bit fits |
| 9 | A faster Hamming kernel helps less end-to-end | M, stronger than expected: hand-written AVX-512 was slowest; POPCNT fastest |
| 10 | Results generalise to other encoders / bigger judged corpora | H — not tested |

## Threats to validity (short)
- Bible queries, gold labels and the Prolog KB were all written by the same author → relational numbers are an optimistic upper-bound-style condition, not automatic extraction.
- One encoder (all-MiniLM-L6-v2, 384-d); one machine (2 vCPU Xeon, 7.8 GB RAM, cgroup v1).
- n = 20 per Bible query type → wide confidence intervals; we report bootstrap 95% CIs and avoid ranking methods whose intervals overlap.
- Synthetic Gaussian vectors in the scaling run say nothing about recall.
