"""Quality metrics + bootstrap confidence intervals."""
from __future__ import annotations

import math

import numpy as np


def recall_at_k(ranked: list[str], rel: dict[str, int], k=10) -> float:
    if not rel:
        return 0.0
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k=10) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def hit_at_k(ranked: list[str], rel: dict[str, int], groups: list[list[str]] | None = None, k=10) -> float:
    """Bible metric. Single-evidence: any relevant passage in top-k. Multi-evidence (groups):
    every evidence group must have a passage in top-k."""
    top = set(ranked[:k])
    if groups:
        return float(all(top & set(g) for g in groups))
    return float(bool(top & set(rel)))


def mrr(ranked: list[str], rel: dict[str, int], k=10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def bootstrap_ci(x, n=2000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_bootstrap(a, b, n=2000, seed=0):
    """CI of mean(a-b) over queries."""
    return bootstrap_ci(np.asarray(a) - np.asarray(b), n=n, seed=seed)
