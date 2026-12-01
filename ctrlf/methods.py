"""Retrieval methods. Each method loads its own index from SSD and answers one query at a time.

search(query) -> list[(doc_index, score)] of length <= K, best first.
Everything a method needs at serving time (encoder, Prolog process, SQLite) is loaded in load()
so that the cgroup charge of the serving process covers it.
"""
from __future__ import annotations

import collections
import json
import math
import re
import sqlite3
from pathlib import Path

import numpy as np

K = 10
RRF_K = 60          # standard reciprocal-rank-fusion constant, fixed a priori
FUSE_DEPTH = 100    # depth of each list fed into fusion
PRF_DOCS = 3        # automatic hint: top dense passages used for feedback
PRF_TERMS = 5       # automatic hint: terms added

STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of
off on once only or other our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves unto thee thou thy thine hath shall ye
saith said came come went""".split())


def terms(q: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", q.lower().replace("’", "'"))
    return [t for t in toks if t not in STOP and len(t) > 1]


def fts_query(ts: list[str]) -> str:
    return " OR ".join('"%s"' % t for t in dict.fromkeys(ts))


def rrf(*lists, depth=FUSE_DEPTH):
    s = collections.defaultdict(float)
    for lst in lists:
        for r, (d, _) in enumerate(lst[:depth]):
            s[d] += 1.0 / (RRF_K + r + 1)
    return sorted(s.items(), key=lambda x: -x[1])


class Method:
    needs_encoder = False

    def __init__(self, idx: Path, k: int = K):
        self.idx, self.k = idx, k

    def load(self):
        if self.needs_encoder:
            import torch
            torch.set_num_threads(1)
            from sentence_transformers import SentenceTransformer
            self.enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def encode(self, q: str) -> np.ndarray:
        return self.enc.encode([q], normalize_embeddings=True, convert_to_numpy=True,
                               show_progress_bar=False)[0].astype(np.float32)


# ------------------------------------------------------------------ lexical
class Exact(Method):
    """Ctrl-F: case-insensitive substring match of the whole query; corpus order, no ranking."""
    def load(self):
        self.con = sqlite3.connect(f"file:{self.idx/'fts.sqlite'}?mode=ro", uri=True)

    def search(self, q):
        pat = "%" + q.replace("%", "").replace("_", "").strip() + "%"
        rows = self.con.execute("SELECT rowid FROM docs WHERE text LIKE ? ORDER BY rowid LIMIT ?",
                                (pat, self.k)).fetchall()
        return [(r[0], 1.0) for r in rows]


class BM25(Method):
    def load(self):
        self.con = sqlite3.connect(f"file:{self.idx/'fts.sqlite'}?mode=ro", uri=True)
        self.con.execute("PRAGMA cache_size=-2000")  # 2 MB page cache inside SQLite; OS cache is charged separately

    def bm25(self, match: str, k: int):
        if not match:
            return []
        rows = self.con.execute("SELECT rowid, bm25(docs) FROM docs WHERE docs MATCH ? ORDER BY bm25(docs) LIMIT ?",
                                (match, k)).fetchall()
        return [(r, -s) for r, s in rows]

    def search(self, q, k=None):
        return self.bm25(fts_query(terms(q)), k or self.k)


class BM25Oracle(BM25):
    """Pilot only: the human-supplied hint is appended to the query (an oracle, not a method)."""
    hints: dict = {}

    def search(self, q, k=None):
        return self.bm25(fts_query(terms(q + " " + self.hints.get(q, ""))), k or self.k)


# ------------------------------------------------------------------ dense
class DenseF32(Method):
    needs_encoder = True
    mmap = False

    def load(self):
        super().load()
        self.E = np.load(self.idx / "emb_f32.npy", mmap_mode="r" if self.mmap else None)

    def scores_topk(self, qv, k):
        s = self.E @ qv
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return [(int(i), float(s[i])) for i in top]

    def search(self, q, k=None):
        return self.scores_topk(self.encode(q), k or self.k)


class DenseF32Mmap(DenseF32):
    mmap = True


class TurboVec(Method):
    needs_encoder = True
    bits = 4
    rescore_depth = 0

    def load(self):
        super().load()
        import turbovec
        self.ix = turbovec.TurboQuantIndex.load(str(self.idx / f"tv{self.bits}.tv"))
        self.ix.prepare()
        if self.rescore_depth:
            self.E = np.load(self.idx / "emb_f32.npy", mmap_mode="r")  # float32 rows stay on SSD

    def shortlist(self, qv, k):
        sc, ids = self.ix.search(qv[None, :], k)
        return [(int(i), float(s)) for i, s in zip(ids[0], sc[0]) if i >= 0]

    def search(self, q, k=None):
        k = k or self.k
        qv = self.encode(q)
        if not self.rescore_depth:
            return self.shortlist(qv, k)
        cand = np.array(sorted(d for d, _ in self.shortlist(qv, self.rescore_depth)))
        s = np.asarray(self.E[cand]) @ qv
        o = np.argsort(-s, kind="stable")[:k]
        return [(int(cand[i]), float(s[i])) for i in o]


class Binary1(Method):
    """1-bit sign codes, Hamming distance (post-hoc sign hashing, not a learned BPR hash)."""
    needs_encoder = True
    rescore_depth = 0

    def load(self):
        super().load()
        self.C = np.load(self.idx / "bin1.npy")
        if self.rescore_depth:
            self.E = np.load(self.idx / "emb_f32.npy", mmap_mode="r")

    def search(self, q, k=None):
        k = k or self.k
        qv = self.encode(q)
        qc = np.packbits(qv > 0)
        ham = np.bitwise_count(np.bitwise_xor(self.C, qc)).sum(axis=1, dtype=np.int32)
        depth = max(k, self.rescore_depth)
        depth = min(depth, len(ham))
        top = np.argpartition(ham, depth - 1)[:depth]
        top = top[np.lexsort((top, ham[top]))]           # ties broken by doc index
        if not self.rescore_depth:
            return [(int(i), -float(ham[i])) for i in top[:k]]
        cand = np.sort(top)
        s = np.asarray(self.E[cand]) @ qv
        o = np.argsort(-s, kind="stable")[:k]
        return [(int(cand[i]), float(s[i])) for i in o]


# ------------------------------------------------------------------ hybrids
class HybridRRF(Method):
    """BM25 + dense float32 (mmap) fused with RRF."""
    needs_encoder = True

    def load(self):
        super().load()
        self.lex = BM25(self.idx); self.lex.load()
        self.E = np.load(self.idx / "emb_f32.npy", mmap_mode="r")
        self.den = DenseF32(self.idx); self.den.E = self.E; self.den.enc = self.enc

    def search(self, q, k=None):
        k = k or self.k
        return rrf(self.lex.search(q, FUSE_DEPTH), self.den.search(q, FUSE_DEPTH))[:k]


class BM25DenseHint(HybridRRF):
    """Automatic hint: add the PRF_TERMS rarest-in-corpus terms from the top dense passages to the BM25 query.
    Uses only the query and the corpus (no labels)."""
    def load(self):
        super().load()
        self.N = self.lex.con.execute("SELECT count(*) FROM docs").fetchone()[0]
        self.text = lambda i: self.lex.con.execute("SELECT text FROM docs WHERE rowid=?", (i,)).fetchone()[0]
        try:  # fts5vocab gives document frequencies straight from the SSD index
            self.lex.con.execute("CREATE VIRTUAL TABLE temp.v USING fts5vocab(main, docs, row)")
        except sqlite3.OperationalError:
            pass

    def df(self, term):
        r = self.lex.con.execute("SELECT doc FROM temp.v WHERE term=?", (term,)).fetchone()
        return r[0] if r else 0

    def search(self, q, k=None):
        k = k or self.k
        qt = set(terms(q))
        tf = collections.Counter()
        for d, _ in self.den.search(q, PRF_DOCS):
            tf.update(t for t in terms(self.text(d)) if t not in qt and not t.isdigit())
        scored = []
        for t, c in tf.items():
            df = self.df(t) or self.df(t[:-1]) or 1
            scored.append((c * math.log(self.N / df), t))
        hint = [t for _, t in sorted(scored, reverse=True)[:PRF_TERMS]]
        self.last_hint = hint
        return self.lex.bm25(fts_query(terms(q) + hint), k)


# ------------------------------------------------------------------ symbolic (Bible)
class Rules(BM25):
    """Rules alone: SWI-Prolog resolves aliases/relations to surface names; candidates are passages
    containing a resolved name, ranked by BM25 over query terms + names. No names -> no result."""
    def load(self):
        super().load()
        from .symbolic import Resolver
        self.res = Resolver()

    def names(self, q):
        ns = self.res.names(q)
        self.last_names = ns
        return [n.lower() for n in ns]

    def search(self, q, k=None):
        ns = self.names(q)
        if not ns:
            return []
        nm = fts_query(ns)
        return self.bm25(f"({nm}) AND ({fts_query(ns + terms(q))})", k or self.k)


class BM25Rules(Rules):
    """BM25 with the query expanded by rule-derived names (union of both signals)."""
    def search(self, q, k=None):
        return self.bm25(fts_query(terms(q) + self.names(q)), k or self.k)


class RulesHybrid(Rules):
    """BM25+rules fused with dense float32 via RRF."""
    needs_encoder = True

    def load(self):
        super().load()
        Method.load(self)
        self.den = DenseF32(self.idx); self.den.enc = self.enc
        self.den.E = np.load(self.idx / "emb_f32.npy", mmap_mode="r")

    def search(self, q, k=None):
        k = k or self.k
        lex = self.bm25(fts_query(terms(q) + self.names(q)), FUSE_DEPTH)
        return rrf(lex, self.den.search(q, FUSE_DEPTH))[:k]


class RulesHybridTV4(RulesHybrid):
    """Same hybrid but the dense side is turbovec 4-bit (no float32 at all)."""
    def load(self):
        Rules.load(self)
        Method.load(self)
        self.tv = TurboVec(self.idx); self.tv.enc = self.enc
        import turbovec
        self.tv.ix = turbovec.TurboQuantIndex.load(str(self.idx / "tv4.tv")); self.tv.ix.prepare()

    def search(self, q, k=None):
        k = k or self.k
        lex = self.bm25(fts_query(terms(q) + self.names(q)), FUSE_DEPTH)
        return rrf(lex, self.tv.shortlist(self.encode(q), FUSE_DEPTH))[:k]


def _tv(bits, depth=0):
    return type(f"TV{bits}R{depth}", (TurboVec,), {"bits": bits, "rescore_depth": depth})


def _b1(depth=0):
    return type(f"B1R{depth}", (Binary1,), {"rescore_depth": depth})


METHODS = {
    "exact": Exact,
    "bm25": BM25,
    "bm25-oracle-hint": BM25Oracle,
    "dense-f32": DenseF32,
    "dense-f32-mmap": DenseF32Mmap,
    "tv4": _tv(4), "tv3": _tv(3), "tv2": _tv(2),
    "bin1": _b1(),
    "tv4+rescore50": _tv(4, 50), "tv2+rescore50": _tv(2, 50), "tv2+rescore200": _tv(2, 200),
    "bin1+rescore50": _b1(50), "bin1+rescore200": _b1(200), "bin1+rescore1000": _b1(1000),
    "hybrid-bm25-dense": HybridRRF,
    "bm25+auto-hint": BM25DenseHint,
    "rules": Rules,
    "bm25+rules": BM25Rules,
    "bm25+rules+dense": RulesHybrid,
    "bm25+rules+tv4": RulesHybridTV4,
}
SYMBOLIC = {"rules", "bm25+rules", "bm25+rules+dense", "bm25+rules+tv4"}
