"""Read-only Git object and event audit. No remote mutation and no raw data required."""
from pathlib import Path,PurePosixPath
from collections import Counter
import os
import hashlib
import json
import csv
import re
import subprocess as sp
import argparse

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/"experiments/r39"
START="537a160c3273c4f89dfa8258226f84771eba2d82"
SNAP=json.loads((DOC/"remote_snapshot.json").read_text())
BRANCH={r["name"]:r["sha"]for r in SNAP["branches"]}
TAGS={r["name"]:r["sha"]for r in SNAP["tags"]}
COMMIT=BRANCH["main"]
assert __debug__


def git(*args):
    return sp.check_output(["git","-c","core.quotepath=false",*args],cwd=ROOT,
            env={**os.environ,"GIT_NO_LAZY_FETCH":"1","GIT_ALLOW_PROTOCOL":"file"})


def txt(*args):
    return git(*args).decode().strip()


def tree(sha):
    paths={}
    for rec in git("ls-tree","-r","-z",sha).split(b"\0"):
        if not rec:
            continue
        meta,path=rec.decode().split("\t",1)
        _,typ,oid=meta.split()
        assert typ=="blob"and path not in paths
        paths[path]=oid
    return paths


def objects(commits):
    ids=git("rev-list","--objects","--no-object-names",*commits).splitlines()
    assert len(ids)==len(set(ids))
    counts=Counter()
    sizes=Counter()
    # Feed bounded batches, then verify the actual type, length and every returned byte.
    for i in range(0,len(ids),192):
        batch=ids[i:i+192]
        g=sp.Popen(["git","cat-file","--batch"],cwd=ROOT,stdin=sp.PIPE,stdout=sp.PIPE,
             env={**os.environ,"GIT_NO_LAZY_FETCH":"1","GIT_ALLOW_PROTOCOL":"file"})
        g.stdin.write(b"\n".join(batch)+b"\n")
        g.stdin.close()
        for obj in batch:
            oid,kind,n=g.stdout.readline().rstrip(b"\n").split()
            assert obj==oid and kind in (b"commit",b"tree",b"blob",b"tag")
            h=hashlib.sha1(kind+b" "+n+b"\0")
            left=int(n)
            while left:
                data=g.stdout.read(min(left,1024*1024))
                assert data
                left-=len(data)
                h.update(data)
            assert h.hexdigest().encode()==oid and g.stdout.read(1)==b"\n"
            counts[kind.decode()]+=1
            sizes[kind.decode()]+=int(n)
        assert not g.stdout.read(1) and g.wait()==0
        g.stdout.close()
    return dict(counts=dict(counts),bytes=dict(sizes),objects=len(ids))


def events(head):
    history=txt("log","--reverse","--format=%H %s",START+".."+head).splitlines()
    assert history
    prev=START
    visited=set()
    for row in history:
        point,key,title=row.split(" ",2)
        assert re.fullmatch("AS-R39[A-Z]+[0-9]+",key)and key not in visited
        assert txt("rev-parse",point+"^")==prev
        modified=txt("diff","--name-only",prev,point).splitlines()
        logs=[v for v in modified if re.fullmatch(r"logs/daily/\d{4}-\d\d-\d\d\.md",v)]
        assert len(logs)==1,key
        log=txt("show",point+":"+logs[0])
        assert log.count("## "+key+"　"+title)==1,key
        for p in ["AGENTS.md","README.md","RESEARCH.md","docs/09_研究主线与执行计划.md","docs/17_并行执行提示词.md"]:
            assert p in modified and txt("show",point+":"+p).splitlines()[2].startswith("**"+key+" "),key
        assert "experiments/r39/README.md"in modified
        assert "**"+key+"**"in txt("show",point+":experiments/r39/README.md")
        visited.add(key)
        prev=point
    assert prev==head
    return dict(count=len(visited),first=history[0].split()[1],latest=history[-1].split()[1])


def exports(snapshot):
    with (DOC/"copies_removed.csv").open()as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len({a["file"]for a in rows})==33
    for line in rows:
        rel=PurePosixPath(line["file"])
        target=line["public"]
        assert not rel.is_absolute()and ".."not in rel.parts
        assert snapshot[target]==line["object"]and target.startswith("experiments/r39/")
        raw=git("cat-file","blob",line["object"])
        assert len(raw)==int(line["bytes"]) and hashlib.sha256(raw).hexdigest()==line["sha256"]
    return dict(copies=len(rows),bytes=sum(int(r["bytes"])for r in rows),
                allocated_before=sum(int(r["blocks"])for r in rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--head",default=COMMIT)
    parser.add_argument("--all-refs",action="store_true")
    parser.add_argument("--objects",action="store_true")
    parser.add_argument("--write",type=Path)
    args=parser.parse_args()
    head=txt("rev-parse","--verify","--end-of-options",args.head+"^{commit}")
    assert re.fullmatch("[0-9a-f]{40}",head)
    assert COMMIT==txt("merge-base",head,COMMIT)
    snap=tree(COMMIT)
    refs=list(dict.fromkeys([head,*BRANCH.values(),*TAGS.values()]))if args.all_refs else [head]
    result=dict(reference=COMMIT,head=head,tree=txt("rev-parse",head+"^{tree}"),
           main_commits=int(txt("rev-list","--count",head)),selected_commits=int(txt("rev-list","--count",*refs)),
           snapshot_paths=len(snap),paths=len(tree(head)),events=events(head),exports=exports(snap))
    if args.objects:
        result["contents"]=objects(refs)
    if args.all_refs:
        result["archive_branch_delta"]=txt("diff","--name-only",BRANCH["archive/d57-20261227"]+"^",
                 BRANCH["archive/d57-20261227"]).splitlines()
        result.update(branches=len(BRANCH),tags=len(TAGS),releases=len(SNAP["releases"]),
            assets=sum(len(g["assets"])for g in SNAP["releases"]),
            asset_bytes=sum(a["size"]for g in SNAP["releases"]for a in g["assets"]))
    print(json.dumps(result,ensure_ascii=False))
    if args.write:
        args.write.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
