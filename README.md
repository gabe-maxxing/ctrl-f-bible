# I tried to Ctrl-F the Bible without holding the index in RAM

> Ctrl-F finds the words you type. Type "injured stranger" and you miss the man who was "wounded… and left half dead".

This repo measures what retrieval methods **lose** and what they **cost** when the whole pipeline must fit in a hard memory cap: **4 GiB and 1 GiB, enforced with cgroups, page cache included**.

- **Lexical**: Ctrl-F (substring), SQLite FTS5/BM25 on SSD, BM25 + automatic hint
- **Lossy dense**: float32, turbovec 4/3/2-bit, 1-bit Hamming, with/without float32 rescoring from SSD
- **Symbolic–neural**: SWI-Prolog aliases + kinship/succession rules, alone, with BM25, and fused with dense

Queries are split into **literal**, **paraphrase** and **relational** (KJV Bible, 60 audited queries) plus public BEIR sets (SciFact, NFCorpus, FiQA). A Rust scaling run (1M / 10M × 768-d) measures cost, including a portable vs POPCNT vs hand-written AVX-512 Hamming kernel.

> 🚧 **Status: harness done, full benchmark running.** Results, paper, and plots land in `results/`, `paper/`, `blog/` once every number is measured. No number in this repo is estimated.

## Layout
```
ctrlf/        harness: data, build, methods, serve, metrics, Prolog KB + resolver
bible/        60 Bible queries (literal / paraphrase / relational) + pilot
scripts/      run_matrix (cgroup runner), summarize, query audit
rust/         ctrlf-scan: streaming scans over packed codes, 3 Hamming kernels
docs/         RESEARCH_BRIEF.md, PROTOCOL.md, CODEX_TASKS.md
```

See [`docs/PROTOCOL.md`](docs/PROTOCOL.md) to reproduce.

Built by [Gabriel Van Langenhove](https://corvus.gent) · Corvus
