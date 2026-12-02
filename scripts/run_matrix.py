"""Run dataset x method x memory budget, each serving process in its own cgroup-v1 memory cgroup.

The cgroup charges anonymous memory AND page cache the process faults in, so mmap'd / SSD-backed
indexes pay for what they actually touch. Page cache is dropped before every run (cold start);
latency percentiles are measured after warm-up (warm). An OOM kill is recorded as an outcome.

usage: python scripts/run_matrix.py <datasets,comma> <methods,comma|all> <budgets GiB,comma> [reps]
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ctrlf.methods import METHODS, SYMBOLIC  # noqa: E402
from ctrlf.lowmem import LOWMEM_METHODS, LOWMEM_SYMBOLIC  # noqa: E402
METHODS.update(LOWMEM_METHODS); SYMBOLIC = SYMBOLIC | LOWMEM_SYMBOLIC

CG = Path("/sys/fs/cgroup/memory/ctrlf")
TIMEOUT_S = int(os.environ.get("CTRLF_TIMEOUT", 3600))


def cg_write(p: Path, v):
    p.write_text(str(v))


def command(ds, method, out, reps):
    """Python methods run via ctrlf.serve; 'rust:<spec>' methods run the hybrid Rust binary."""
    if not method.startswith("rust:"):
        return [sys.executable, "-m", "ctrlf.serve", ds, method, str(out), str(reps)]
    from ctrlf.data import load
    qf = Path(f"/tmp/queries_{ds}.jsonl")
    if ds.startswith("syn"):          # synthetic cost-only indexes reuse SciFact's real queries
        qf = Path("/tmp/queries_scifact.jsonl")
    elif not qf.exists():
        D = load(ds)
        qf.write_text("".join(json.dumps({"qid": q, "text": t}) + "\n" for q, t in D.queries.items()))
    import onnxruntime
    lib = next((Path(onnxruntime.__file__).parent / "capi").glob("libonnxruntime.so.*"))
    idx = ROOT / "indexes" / ("bible" if ds.startswith("bible") else ds)
    return [str(ROOT / "rust-serve" / "target" / "release" / "ctrlf-serve"), str(idx), str(qf), method[5:], str(out), str(reps),
            str(lib), str(ROOT / "models"), str(ROOT / "ctrlf")]


def run_one(ds, method, gib, reps):
    out_dir = ROOT / "results" / "runs" / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{method}@{gib}GiB"
    out = out_dir / f"{tag}.jsonl"
    cg = CG / f"{ds}_{method.replace('+', 'p')}_{gib}".replace(".", "_")
    CG.mkdir(exist_ok=True)
    if cg.exists():
        cg.rmdir()
    cg.mkdir()
    cg_write(cg / "memory.limit_in_bytes", int(gib * 2**30))
    try:
        cg_write(cg / "memory.memsw.limit_in_bytes", int(gib * 2**30))
    except OSError:
        pass
    cg_write(cg / "memory.swappiness", 0)
    subprocess.run(["sync"]); Path("/proc/sys/vm/drop_caches").write_text("3")
    procs = str(cg / "cgroup.procs")

    def enter():
        with open(procs, "w") as f:
            f.write(str(os.getpid()))

    t = time.perf_counter()
    try:
        p = subprocess.run(command(ds, method, out, reps),
                           cwd=ROOT, preexec_fn=enter, capture_output=True, text=True, timeout=TIMEOUT_S)
        rc, err = p.returncode, p.stderr[-2000:]
        status = "ok" if rc == 0 else ("oom" if rc in (-9, 137) else "error")
    except subprocess.TimeoutExpired:
        rc, err, status = None, "", "timeout"
    wall = time.perf_counter() - t
    peak = int((cg / "memory.max_usage_in_bytes").read_text())
    failcnt = int((cg / "memory.failcnt").read_text())
    oom_kill = "oom_kill 1" in (cg / "memory.oom_control").read_text()
    if oom_kill:
        status = "oom"
    time.sleep(0.2)
    try:
        cg.rmdir()
    except OSError:
        pass
    rec = {"dataset": ds, "method": method, "budget_gib": gib, "status": status, "returncode": rc,
           "peak_cgroup_bytes": peak, "failcnt": failcnt, "wall_s": wall, "reps": reps, "stderr_tail": err if status != "ok" else ""}
    meta = Path(str(out) + ".meta.json")
    if status == "ok" and meta.exists():
        rec.update(json.loads(meta.read_text()))
    with open(ROOT / "results" / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{ds:10s} {tag:28s} {status:7s} peak={peak/2**20:8.1f} MiB  wall={wall:6.1f}s", flush=True)
    return rec


def env_record():
    import numpy, sqlite3
    info = {"python": platform.python_version(), "platform": platform.platform(), "numpy": numpy.__version__,
            "sqlite": sqlite3.sqlite_version, "cpu": subprocess.getoutput("lscpu | grep 'Model name'").split(":")[-1].strip(),
            "ncpu": os.cpu_count(), "mem_total_kib": subprocess.getoutput("grep MemTotal /proc/meminfo").split()[1],
            "swipl": subprocess.getoutput("swipl --version"), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for mod in ("torch", "sentence_transformers", "turbovec", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            info[mod] = f"unavailable: {e}"
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(info, open(ROOT / "results" / "environment.json", "w"), indent=2)


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    meths = list(METHODS) if sys.argv[2] == "all" else sys.argv[2].split(",")
    budgets = [float(b) for b in sys.argv[3].split(",")]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    env_record()
    for ds in dss:
        for m in meths:
            if ds.startswith("syn") and not m.startswith("rust:"):
                continue
            if (m in SYMBOLIC or "rules" in m) and not ds.startswith("bible"):
                continue
            if m == "bm25-oracle-hint" and ds != "bible-pilot":
                continue
            for b in budgets:
                run_one(ds, m, b, reps)
