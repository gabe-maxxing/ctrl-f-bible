"""Scaling run (cost only): each scan / serve process in its own memory cgroup, cold page cache.
usage: sudo python scripts/scaling.py"""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
CG = Path("/sys/fs/cgroup/memory/ctrlf_scale")
BIN = str(ROOT / "rust" / "target" / "release" / "ctrlf-scan")
OUT = ROOT / "results" / "scaling.jsonl"

def run(cmd, gib, tag):
    CG.mkdir(exist_ok=True)
    cg = CG / tag.replace("/", "_").replace(".", "_")
    if cg.exists(): cg.rmdir()
    cg.mkdir()
    (cg / "memory.limit_in_bytes").write_text(str(int(gib * 2**30)))
    try: (cg / "memory.memsw.limit_in_bytes").write_text(str(int(gib * 2**30)))
    except OSError: pass
    subprocess.run(["sync"]); Path("/proc/sys/vm/drop_caches").write_text("3")
    procs = str(cg / "cgroup.procs")
    def enter():
        open(procs, "w").write(str(os.getpid()))
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, preexec_fn=enter, capture_output=True, text=True, timeout=1800)
        status = "ok" if p.returncode == 0 else ("oom" if p.returncode in (-9, 137) else "error")
        out = p.stdout.strip().splitlines()
    except subprocess.TimeoutExpired:
        status, out = "timeout", []
    rec = {"tag": tag, "budget_gib": gib, "status": status, "wall_s": time.perf_counter() - t,
           "peak_cgroup_bytes": int((cg / "memory.max_usage_in_bytes").read_text())}
    if "oom_kill 1" in (cg / "memory.oom_control").read_text(): rec["status"] = "oom"
    if rec["status"] == "ok" and out:
        d = json.loads(out[-1]); d.pop("lat_s", None); rec.update(d)
    time.sleep(0.2)
    try: cg.rmdir()
    except OSError: pass
    with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"{tag:40s} {gib:g}GiB {rec['status']:7s} peak={rec['peak_cgroup_bytes']/2**20:8.0f}MiB p50={rec.get('p50_s',float('nan'))*1e3:9.1f}ms", flush=True)

if __name__ == "__main__":
    for N, d, nq in (("1M", "scaling/1M", 100), ("10M", "scaling/10M", 20)):
        dd = str(ROOT / d)
        combos = [("bin1", "stream", "portable"), ("bin1", "stream", "popcnt"), ("bin1", "stream", "avx512"),
                  ("bin1", "ram", "portable"), ("bin1", "ram", "popcnt"), ("bin1", "ram", "avx512"),
                  ("sq4", "stream", "portable"), ("sq4", "ram", "portable")]
        if N == "1M": combos += [("f32", "stream", "portable"), ("f32", "ram", "portable")]
        for gib in (1.0, 4.0):
            for kind, mode, kern in combos:
                run([BIN, "scan", dd, kind, mode, kern, str(nq), "10"], gib, f"{N}/{kind}/{mode}/{kern}")
            for bits in (4, 2):
                n = 1_000_000 if N == "1M" else 10_000_000
                if (ROOT / "scaling" / f"tv{bits}_{n}.tv").exists():
                    run([sys.executable, str(ROOT / "scripts" / "tv_scale.py"), "serve", str(n), str(bits), str(nq)], gib, f"{N}/tv{bits}")
