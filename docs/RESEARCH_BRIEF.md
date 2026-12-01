# Research brief — Ctrl-F the Bible without holding the index in RAM

**Author:** Gabriel Van Langenhove (Corvus) · **Status:** v0.1, first measured run on one 2-vCPU VM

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
Every expected result carries its status. **H** = hypothesis, **P** = pilot observation, **M** = measured in this repo (see `results/`).

| # | Statement | Status |
|---|---|---|
| 1 | BM25 finds literal Bible queries and misses paraphrases | M — see `results/summary.md` |
| 2 | A hand-given hint "Samaritan" puts Luke 10 on top | P in the original pilot; **not reproduced** here (Luke 17's Samaritan leper ranks first) |
| 3 | An automatically derived hint (dense PRF) helps paraphrase queries | M |
| 4 | 4-bit turbovec loses little vs float32 on BEIR | M |
| 5 | Low-bit and lexical methods fail on largely *different* queries | M (Jaccard table) |
| 6 | Rules + BM25 recover relational queries that both BM25 and dense miss | M on author-written queries with an author-written KB — optimistic, see threats |
| 7 | The query encoder, not the index, dominates peak memory at Bible/BEIR scale | M |
| 8 | 10M × 768 float32 does not fit 4 GiB; 4-bit does on arithmetic | Arithmetic (31 GB / 3.84 GB raw codes, decimal) — scaling run measures the actual peak |
| 9 | The Hamming scan is memory-bandwidth bound, so a faster kernel helps less end-to-end | M (Rust scaling run) |
| 10 | Results generalise to other encoders / bigger judged corpora | H — not tested |

## Threats to validity (short)
- Bible queries, gold labels and the Prolog KB were all written by the same author → relational numbers are an optimistic upper-bound-style condition, not automatic extraction.
- One encoder (all-MiniLM-L6-v2, 384-d); one machine (2 vCPU Xeon, 7.8 GB RAM, cgroup v1).
- n = 20 per Bible query type → wide confidence intervals; we report bootstrap 95% CIs and avoid ranking methods whose intervals overlap.
- Synthetic Gaussian vectors in the scaling run say nothing about recall.
