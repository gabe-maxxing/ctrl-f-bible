"""Print gold verses + lexical overlap so each label can be audited by hand."""
import json,re,sys
sys.path.insert(0,'.')
from ctrlf.data import _kjv, expand_ref
V={}
for b in _kjv():
    for c,ch in enumerate(b['chapters'],1):
        for v,t in enumerate(ch,1): V[f"{b['name']} {c}:{v}"]=t
STOP=set("a an the of and to in on for at by with is was his her he she it its they them their him who that this be as from into up out or but not so then when what which will".split())
tok=lambda s:[w for w in re.findall(r"[a-z]+",s.lower()) if w not in STOP]
stem=lambda w:w[:5]
for f in sys.argv[1:]:
  for line in open(f):
    o=json.loads(line); txt=" ".join(V[v] for r in o['refs'] for v in expand_ref(r))
    qs=set(map(stem,tok(o['query']))); ts=set(map(stem,tok(txt)))
    ov=len(qs&ts)/max(1,len(qs))
    print(f"{o['id']} {o['type'][:4]} overlap={ov:.2f} | {o['query']}\n    {txt[:260]}")
