# Codex task list (prioritised)

Each task: **input → output → acceptance check**. Run everything on a machine where `sudo python scripts/run_matrix.py` works (cgroup v1 or adapt to v2, see T2). Commit as `gabe-maxxing` (or the agent account once set up).

## P0 — makes the paper stronger immediately

**T1. Second encoder.** Repeat the full matrix with `BAAI/bge-small-en-v1.5` and `intfloat/e5-base-v2` (768-d).
- Input: `ctrlf/build.py` with `MODEL` made a CLI flag; index dir suffixed by model.
- Output: `results/runs/<ds>__<model>/`, new rows in `summary.json`.
- Check: SciFact float32 nDCG@10 within ±0.02 of the model card / MTEB value; all checksums of tv/bin1 runs present.

**T2. cgroup v2 port.** `scripts/run_matrix.py` assumes cgroup v1 (`memory.max_usage_in_bytes`).
- Output: auto-detect v2 and use `memory.max` + `memory.peak`.
- Check: the Bible matrix reproduces peak MiB within ±5% on a v2 host.

**T3. Blind relational set.** Have a person who has *not* seen `ctrlf/kb.pl` write 40 new relational Bible questions with gold verses; freeze them in `bible/relational_blind.jsonl` before anyone runs them.
- Check: `scripts/check_bible_queries.py` passes; report rules/BM25+rules/dense on this set as the headline relational number.

**T4. Automatic KB extraction.** Replace the hand-written `kb.pl` facts with facts extracted from the KJV text (regex patterns like "X the son of Y", "X his wife", "called his name X") plus one LLM-extraction variant.
- Output: `ctrlf/kb_auto.pl`, extraction script, cost log (tokens, $), coverage vs `kb.pl`, disk size.
- Check: precision of 100 sampled facts judged by hand; re-run `rules*` methods with the auto KB.

## P1 — scale and systems

**T5. Judged corpus ≥ 1M passages.** Run BM25, tv4, tv2+rescore, bin1+rescore on MS MARCO passage (8.8M) dev-small or BEIR NQ (2.7M).
- Check: OOM/peak/p95 at 1 GiB and 4 GiB recorded; float32 is expected to exceed 4 GiB in RAM at 8.8M×384×4 B = 13.5 GB.

**T6. DiskANN / SPANN baseline.** Add one graph-on-SSD index (e.g. `diskannpy`) under the same cgroup.
- Check: recall@10 vs float32 brute force on FiQA reported next to tv4.

**T7. Repeated runs.** 5 repeats of the whole matrix with fresh processes; report median and IQR of p95 and peak.

## P2 — the language experiments

**T8. OCaml Bigarray scan.** Port the `bin1` streaming scan from `rust/src/main.rs` to OCaml (Bigarray + `Int64` popcount).
- Input: `scaling/1M/bin1.codes`, same 100 queries.
- Output: `ocaml/`, JSON line in `results/scaling.jsonl` with identical schema.
- Check: checksum equals the Rust run; report minor/major heap words (`Gc.stat`) and latency.

**T9. Q# stretch.** Grover search over an 8–16 item synthetic candidate set with a marked best match.
- Output: `quantum/`, circuit depth, qubit count, T-count, state-preparation cost reported separately.
- Check: stays out of every RAM/latency chart; documented as a demonstration only.
