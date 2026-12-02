"""Turbovec at scale (cost only). build: python scripts/tv_scale.py build <n> <bits>; serve: ... serve <n> <bits> <nq>"""
import json, os, resource, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("RAYON_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
D = 768

def vecs(n, chunk=200_000, seed=7):
    rng = np.random.default_rng(seed)
    for s in range(0, n, chunk):
        x = rng.standard_normal((min(chunk, n - s), D), dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        yield x

def build(n, bits):
    import turbovec
    t = time.perf_counter()
    ix = turbovec.TurboQuantIndex(dim=D, bit_width=bits)
    first = True
    for x in vecs(n):
        if first:
            ix.calibrate(x[:2000]); first = False
        ix.add(x)
    p = ROOT / "scaling" / f"tv{bits}_{n}.tv"
    ix.write(str(p))
    print(json.dumps({"n": n, "bits": bits, "build_s": time.perf_counter() - t, "ssd_bytes": p.stat().st_size,
                      "peak_rss_build_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}))

def serve(n, bits, nq):
    import turbovec
    t = time.perf_counter()
    ix = turbovec.TurboQuantIndex.load(str(ROOT / "scaling" / f"tv{bits}_{n}.tv")); ix.prepare()
    load_s = time.perf_counter() - t
    q = np.random.default_rng(99).standard_normal((nq, D), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    ix.search(q[:1], 10)
    lat = []
    for i in range(nq):
        t = time.perf_counter(); ix.search(q[i:i+1], 10); lat.append(time.perf_counter() - t)
    lat.sort()
    print(json.dumps({"kind": f"tv{bits}", "mode": "ram", "kernel": "turbovec", "n": n, "dim": D, "nq": nq, "load_s": load_s,
                      "p50_s": lat[len(lat)//2], "p95_s": lat[int(0.95*(len(lat)-1))], "mean_s": sum(lat)/len(lat),
                      "index_bytes": (ROOT / "scaling" / f"tv{bits}_{n}.tv").stat().st_size}))

if __name__ == "__main__":
    if sys.argv[1] == "build": build(int(sys.argv[2]), int(sys.argv[3]))
    else: serve(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
