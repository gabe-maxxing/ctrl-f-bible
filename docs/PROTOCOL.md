# Benchmark protocol v1 (frozen before the test run)

All parameters below were fixed before the first full run. Nothing was tuned on test queries; where we sweep a parameter (rescoring depth, bit width) we report **every** setting.

## Corpora and labels
| Set | Docs | Queries (test) | Labels | Unit |
|---|---|---|---|---|
| KJV Bible (`bible`) | 6,704 passages | 60 (20 literal / 20 paraphrase / 20 relational) | author-written gold verse refs, audited by `scripts/check_bible_queries.py` | fixed 5-verse windows per chapter (`ctrlf/data.py`) |
| BEIR SciFact | 5,183 | 300 | public qrels (binary) | title + abstract |
| BEIR NFCorpus | 3,633 | 323 | public qrels (graded) | title + abstract |
| BEIR FiQA-2018 | 57,638 | 648 | public qrels (binary) | post |

- KJV source: `thiagobodruk/bible` `json/en_kjv.json` (public domain text). BEIR zips from the official UKP mirror.
- A Bible passage is relevant if it contains any gold verse. Queries with `need_all` (R18, R19) require *every* evidence group in the top-10.
- Bible metric: **hit@10** (+ MRR@10). BEIR metric: **recall@10** (+ nDCG@10). Bootstrap 95% CIs (2,000 resamples, seed 0); paired bootstrap for Δ vs BM25.
- Pilot (`bible-pilot`, 3 queries) is a *re-creation*: the original four paraphrases were not in the handoff. The "Samaritan" run is an **oracle** and is excluded from Pareto fronts.

## Methods (serving)
| Method | Index on SSD | What sits in RAM at serving |
|---|---|---|
| `exact` | FTS5 db | SQLite; `LIKE '%query%'` full scan (Ctrl-F) |
| `bm25` | FTS5 (porter) | SQLite, 2 MB page cache + OS cache |
| `dense-f32` | float32 `.npy` | full matrix + MiniLM encoder |
| `dense-f32-mmap` | float32 `.npy` | mmap; pages charged as touched |
| `tv{2,3,4}` | turbovec `.tv` (TQ+ calibrated on 2,000 random docs, seed 13) | turbovec index + encoder |
| `bin1` | packed sign bits | codes + encoder; Hamming, ties by doc index |
| `*+rescoreD` | low-bit + float32 `.npy` | low-bit shortlist of depth D, float32 rows read from SSD via mmap |
| `hybrid-bm25-dense` | FTS5 + float32 | RRF (k=60, depth 100) |
| `bm25+auto-hint` | FTS5 + float32 | top-3 dense passages → 5 highest tf·idf new terms appended to the BM25 query (no labels used) |
| `rules` | FTS5 + `kb.pl` | SWI-Prolog resolves aliases/relations → passages containing a resolved name, ranked by BM25; no name → empty result |
| `bm25+rules` | FTS5 + `kb.pl` | BM25 over query terms ∪ resolved names |
| `bm25+rules+dense` / `+tv4` | + float32 / tv4 | RRF of the above with dense |

Encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-d, normalised, cosine = dot).

## Resource accounting
- Every serving run is its own process in a fresh **cgroup v1 memory cgroup** with `limit_in_bytes = budget` (1 GiB = 1.074 GB, 4 GiB = 4.295 GB), `memsw` limit equal, swappiness 0. The peak is `memory.max_usage_in_bytes`, which **includes page cache** faulted in by the process and its children (SWI-Prolog). Python interpreter and imports are charged too — that is what a deployed pipeline pays.
- `sync; echo 3 > /proc/sys/vm/drop_caches` before every run (cold start). Load time and first-query latency recorded separately.
- Latency: single thread (`OMP/MKL/RAYON_NUM_THREADS=1`, `torch.set_num_threads(1)`), queries one at a time, 10 warm-up queries, then 3 passes; p50/p95 over passes 2–3. Includes query encoding, rule engine and rescoring. Answer generation is out of scope.
- Index build: measured separately (wall time, 2 threads allowed for encoding), SSD bytes = sum of index files the method reads. Encoding time is charged to every dense-using method.
- OOM kill and timeout (3,600 s) are recorded as outcomes, not dropped.

## Scaling run (cost only)
`rust/` generates N × 768 Gaussian vectors (xorshift seed 7) and writes 1-bit sign codes, 4-bit scalar codes, and float32 for N = 1M. Scans: streaming from SSD (32 MiB windows) or fully in RAM, under the same cgroups. 100 queries, k = 10. Kernels for 1-bit: portable (baseline x86-64, no POPCNT), `popcnt` target feature, hand-written AVX-512 VPOPCNTDQ; rankings must produce identical checksums. Turbovec 4/2-bit is measured at 1M and 10M via its Python API. **No relevance claims** are attached to these runs.

## Reproduce
```bash
pip install -r requirements.txt && apt-get install swi-prolog-nox
python scripts/fetch_data.py                       # BEIR + KJV
for d in bible scifact nfcorpus fiqa; do python -m ctrlf.build $d; done
sudo python scripts/run_matrix.py bible,bible-pilot,scifact,nfcorpus,fiqa all 4,1
python scripts/summarize.py && python scripts/plots.py
sudo bash scripts/scaling.sh
```
`run_matrix.py` needs root for cgroup v1 and `drop_caches`.
