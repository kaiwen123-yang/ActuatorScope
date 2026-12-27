"""Read the R38 close and all known public refs without expanding the sparse checkout."""
import argparse
import ast
import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'r38'))
import history38 as old
from public_audit38 import tree, blobs

BASE = '537a160c3273c4f89dfa8258226f84771eba2d82'
REFS = {**old.REFS, "main": BASE}


def inventory(dest):
    old.OUT = dest
    old.MAIN = BASE
    old.REFS = REFS
    old.history()
    obj = json.loads((dest / "inventory.json").read_text())
    assert not obj["exceptions"]
    # Keep all titles and instructions on the host for targeted study. Publish only pointers.
    uses = collections.defaultdict(list)
    for ref in (BASE, *[v for k, v in REFS.items() if k.startswith("codex/")]):
        for key, oid in tree(ref).items():
            if key.endswith((".md", ".py", ".m", ".cu", ".cpp", ".h", ".hpp", ".sh")):
                uses[oid].append((key, ref[:7]))
    summary = []
    for oid, kind, raw in blobs(sorted(uses)):
        assert kind == "blob"
        path, rev = uses[oid][0]
        s = raw.decode("utf-8-sig")
        if path.endswith(".md"):
            tags = re.findall(r"AS-[A-Z0-9]+", s)
            links = re.findall(r"\]\(([^)# ]+)", s)
            fields = [("#", len(re.findall(r"^#+\s", s, re.M))), ("events", len(set(tags))),
                      ("links", len(links)), ("failure", len(re.findall("失败|更正|作废|退步|否决|未通过|反例", s)))]
        elif path.endswith(".py"):
            nodes = list(ast.walk(ast.parse(s)))
            fields = [("classes", sum(isinstance(n, ast.ClassDef) for n in nodes)),
                      ("defs", sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in nodes)),
                      ("asserts", sum(isinstance(n, ast.Assert) for n in nodes))]
        else:
            fields = []
        summary.append([rev, path, oid[:12], len(s.splitlines()), " ".join(f"{k}={n}" for k,n in fields)])
    with (dest / "reading.csv").open("w",newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["ref","first_path","blob","lines","counts"], *sorted(summary)])
    print("Source and text objects", len(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("history", "release"))
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    if a.part == "history":
        inventory(a.dest)
    else:
        old.OUT = a.dest
        old.release()
        assert json.loads((a.dest/"releases.json").read_text()) == json.loads(Path("experiments/r38/releases.json").read_text())
