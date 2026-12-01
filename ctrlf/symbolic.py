"""Python side of the symbolic retriever: persistent SWI-Prolog process."""
import re, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tokens(q: str) -> list[str]:
    q = q.lower().replace("’", "'")
    q = re.sub(r"(\w)'s\b", r"\1 s", q)
    q = re.sub(r"(\w)s'(\s|$)", r"\1s s\2", q)
    return re.findall(r"[a-z]+", q)


class Resolver:
    def __init__(self):
        self.p = subprocess.Popen(["swipl", str(HERE / "symbolic.pl")], cwd=HERE,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def names(self, query: str) -> list[str]:
        t = tokens(query)
        self.p.stdin.write("q([" + ",".join("'%s'" % x for x in t) + "]).\n")
        self.p.stdin.flush()
        out = self.p.stdout.readline().strip()
        return [n for n in out.split("|") if n]

    def close(self):
        self.p.stdin.close(); self.p.wait()
