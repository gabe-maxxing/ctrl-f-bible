"""Corpus loading: BEIR datasets and the KJV Bible split into fixed 5-verse passages."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VERSES_PER_PASSAGE = 5


@dataclass
class Dataset:
    name: str
    doc_ids: list[str]
    texts: list[str]
    queries: dict[str, str]                      # qid -> text
    qrels: dict[str, dict[str, int]]             # qid -> {doc_id: grade}
    qtype: dict[str, str] = field(default_factory=dict)       # qid -> literal/paraphrase/relational
    need_all: dict[str, list[list[str]]] = field(default_factory=dict)  # multi-evidence groups


# ---------------------------------------------------------------- BEIR
def load_beir(name: str, split: str = "test") -> Dataset:
    d = DATA / name
    doc_ids, texts = [], []
    with open(d / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            doc_ids.append(str(o["_id"]))
            title = o.get("title") or ""
            texts.append((title + ". " + o["text"]).strip(". ") if title else o["text"])
    qrels: dict[str, dict[str, int]] = {}
    with open(d / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            q, doc, s = line.rstrip("\n").split("\t")
            if int(s) > 0:
                qrels.setdefault(q, {})[doc] = int(s)
    queries = {}
    with open(d / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if str(o["_id"]) in qrels:
                queries[str(o["_id"])] = o["text"]
    return Dataset(name, doc_ids, texts, queries, qrels, {q: "beir" for q in queries})


# ---------------------------------------------------------------- Bible
BOOK_ALIASES = {}  # filled lazily: lowercase name -> canonical


def _kjv():
    raw = json.load(open(DATA / "bible" / "kjv.json", encoding="utf-8-sig"))
    for b in raw:
        BOOK_ALIASES[b["name"].lower()] = b["name"]
    return raw


def bible_passages():
    """Return (passage_ids, texts, verse_to_pid). Passage id: 'Luke 10:26-30'."""
    pids, texts, v2p = [], [], {}
    for book in _kjv():
        name = book["name"]
        for ci, chap in enumerate(book["chapters"], start=1):
            for start in range(0, len(chap), VERSES_PER_PASSAGE):
                vs = chap[start:start + VERSES_PER_PASSAGE]
                a, b = start + 1, start + len(vs)
                pid = f"{name} {ci}:{a}-{b}"
                txt = " ".join(re.sub(r"\s+", " ", v.replace("{", "").replace("}", "")).strip() for v in vs)
                pids.append(pid)
                texts.append(f"{name} {ci}. {txt}")
                for v in range(a, b + 1):
                    v2p[f"{name} {ci}:{v}"] = pid
    return pids, texts, v2p


def expand_ref(ref: str) -> list[str]:
    """'Luke 10:30-37' -> ['Luke 10:30', ..., 'Luke 10:37']; 'Gen 1:1' stays single."""
    m = re.match(r"^(.+?) (\d+):(\d+)(?:-(\d+))?$", ref.strip())
    if not m:
        raise ValueError(ref)
    book, c, a, b = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    b = int(b) if b else a
    return [f"{book} {c}:{v}" for v in range(a, b + 1)]


def load_bible(qfile: Path | None = None) -> Dataset:
    pids, texts, v2p = bible_passages()
    qfile = qfile or ROOT / "bible" / "queries.jsonl"
    queries, qrels, qtype, need_all = {}, {}, {}, {}
    with open(qfile, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            qid = o["id"]
            queries[qid] = o["query"]
            qtype[qid] = o["type"]
            groups = []
            rel: dict[str, int] = {}
            for ref in o["refs"]:
                g = sorted({v2p[v] for v in expand_ref(ref)})
                groups.append(g)
                for p in g:
                    rel[p] = 1
            qrels[qid] = rel
            if o.get("need_all"):
                need_all[qid] = groups
    return Dataset("bible-kjv", pids, texts, queries, qrels, qtype, need_all)


def load(name: str) -> Dataset:
    if name in ("bible", "bible-kjv"):
        return load_bible()
    if name == "bible-pilot":
        return load_bible(ROOT / "bible" / "pilot.jsonl")
    return load_beir(name)
