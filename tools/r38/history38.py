"""Inventory pinned public history. Read Git objects directly, including unexpanded paths."""
import argparse
import ast
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import subprocess as sp
import zipfile

MAIN = "a830f4fb97734d8161b723b4553c2e2bd67a8d2e"
REFS = {
    "main": MAIN,
    "codex/p16-design": "a31c6f3eba3c5f43e2c08140f28c7c04925cc3bb",
    "codex/single-motor-design": "a3064045b165c0f7aab334ebceea024590f065b5",
    "archive/d57-20261221": "fe7524a834facdf109115a587a2c31daa91179ac",
    "archive/d57-20261224": "e708cccd907a0d3748ec565c01453a868e2985fc",
    "archive/d57-deep-20261224": "e5b6c4107a27efa5b7ec27df57b377689aefb9c0",
    "d57-history-20261221": "17b656da018ad22073fa1e45f7bb12de4ce5126a",
    "d57-archive-20261224": "b102935b68e50201032b66bc899e302b59be458e",
    "d54-archive-20261224": "1ebace14a0712071d2cf143a84be0cc1e48fa230",
}
OUT = Path("experiments/r38")


def git(*args):
    return sp.check_output(["git", "-c", "core.quotePath=false", *args]).decode()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def history():
    main = set(git("rev-list", MAIN).splitlines())
    entries = git("log", "--reverse", "--topo-order", "--format=%H%x09%as%x09%s",
                  *REFS.values()).splitlines()
    with (OUT/"events.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["commit", "date", "main", "title"])
        for row in entries:
            sha, date, title = row.split("\t", 2)
            w.writerow([sha, date, int(sha in main), title])
    names = {}
    for item in git("ls-tree", "-r", "-z", MAIN).split("\0"):
        if item:
            a, path = item.split("\t", 1)
            names.setdefault(a.split()[2], []).append(path)
    ids = sorted(set(git("rev-list", "--objects", "--no-object-names", *REFS.values()).split()))
    cat = sp.Popen(["git", "cat-file", "--batch"], stdin=sp.PIPE, stdout=sp.PIPE)
    counts, sizes, types, scope, parts = (Counter() for _ in range(5))
    summaries, caveats = [], []
    for oid in ids:
        cat.stdin.write((oid+"\n").encode())
        cat.stdin.flush()
        got, kind, n = cat.stdout.readline().decode().split()
        data = cat.stdout.read(int(n))
        assert cat.stdout.read(1) == b"\n" and oid == got and len(data) == int(n)
        # Verify the object using Git's canonical header.
        assert hashlib.sha1(f"{kind} {n}\0".encode()+data).hexdigest() == oid
        counts[kind] += 1
        sizes[kind] += int(n)
        for path in names.get(oid, []):
            ext = Path(path).suffix
            types[ext] += 1
            parts[path.split("/")[0]] += int(n)
            try:
                if ext in (".npz", ".slx", ".zip"):
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        assert z.testzip() is None
                        scope["archive_members"] += len(z.namelist())
                if ext == ".json":
                    json.loads(data)
                    scope["json"] += 1
                if ext == ".py":
                    ast.parse(data)
                    scope["python"] += 1
                if ext in (".csv", ".tsv"):
                    rows = csv.reader(io.StringIO(data.decode("utf-8-sig")), delimiter="," if ext == ".csv" else "\t")
                    scope["tabular_rows_incl_header"] += sum(1 for _ in rows)
                if ext == ".md":
                    doc = data.decode("utf-8-sig")
                    scope["markdown_lines"] += len(doc.splitlines())
                    lines = [s.lstrip("# ").strip() for s in doc.splitlines() if s.startswith("#")]
                    summaries.append((path, len(data), len(lines), lines[0] if lines else ""))
            except (ValueError, SyntaxError, csv.Error, zipfile.BadZipFile) as exc:
                caveats.append([path, type(exc).__name__])
    cat.stdin.close()
    assert cat.wait() == 0 and counts["commit"] == len(entries)
    with (OUT/"documents.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "bytes", "headings", "first_heading"])
        w.writerows(sorted(summaries))
    result = dict(refs=REFS, main_commits=len(main), unique_objects=counts, bytes=sizes,
                  main_files=sum(types.values()), files_by_extension=types, main_bytes=parts,
                  structural_checks=scope, exceptions=caveats,
                  object_set=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    dump(OUT/"inventory.json", result)
    print(result)


def release(cache=None):
    api = "repos/kaiwen123-yang/ActuatorScope/releases"
    all_rows = []
    for tag in list(REFS)[-3:]:
        meta = json.loads(sp.check_output(["gh", "api", api+"/tags/"+tag]))
        for a in sorted(meta["assets"], key=lambda x: x["name"]):
            path = Path(cache)/a["name"] if cache else None
            content = path.read_bytes() if path and path.is_file() else sp.check_output(["gh", "api", api+"/assets/"+str(a["id"]),
                                       "-H", "Accept: application/octet-stream"])
            digest = hashlib.sha256(content).hexdigest()
            assert "sha256:"+digest == a["digest"] and len(content) == a["size"]
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                files = [s for s in z.namelist() if not s.endswith("/")]
                assert len(files) == len(set(files)) and "SHA256SUMS" in files
                actual = {s: hashlib.sha256(z.read(s)).hexdigest() for s in files if s != "SHA256SUMS"}
                expected = {}
                for line in z.read("SHA256SUMS").decode().splitlines():
                    value, name = line.split(maxsplit=1)
                    name = name.removeprefix("*").removeprefix("./")
                    assert name not in expected
                    expected[name] = value
                extra = actual.keys() - expected.keys()
                assert extra <= {"README.md"} and all(actual[k] == v for k, v in expected.items())
                nested = 0
                for name in expected:
                    buf = z.read(name)
                    if name.endswith(".npz"):
                        with zipfile.ZipFile(io.BytesIO(buf)) as part:
                            assert part.testzip() is None
                            nested += len(part.namelist())
                    elif name.endswith(".json"):
                        json.loads(buf)
                    else:
                        raise ValueError(name)
                record = dict(tag=tag, name=a["name"], sha256=digest, bytes=len(content),
                              contents=Counter(Path(n).suffix for n in actual),
                              checks=len(expected), arrays=nested, extra={k: actual[k] for k in extra},
                              manifest=hashlib.sha256(z.read("SHA256SUMS")).hexdigest())
                print(record, flush=True)
                all_rows.append(record)
    assert len(all_rows) == 6
    dump(OUT/"releases.json", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["history", "release"])
    p.add_argument("--cache", help="optional folder with original ZIP files")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    history() if args.part == "history" else release(args.cache)
