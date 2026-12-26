"""Read-only audit of a committed public tree. No GPU, private data or network required."""
from collections import Counter
import argparse
import ast
import csv
import hashlib
import io
import json
import posixpath
import re
from pathlib import Path,PurePosixPath
import subprocess as sp
import urllib.parse
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
FIRST="a830f4fb97734d8161b723b4553c2e2bd67a8d2e"
R="experiments/r38/"
CODE="tools/r38/"
NOTE="logs/daily/"
CENTERS=("AGENTS.md","README.md","RESEARCH.md","docs/09_研究主线与执行计划.md",
         "docs/17_并行执行提示词.md",R+"README.md")
TAG=re.compile(r"AS-R38[A-Z]+\d+")


def git(*args):
    return sp.check_output(["git","-c","core.quotepath=false",*args],cwd=ROOT)


def blobs(keys):
    # Stream each requested object through the object database, never extract real working paths.
    proc=sp.Popen(["git","cat-file","--batch"],cwd=ROOT,stdin=sp.PIPE,stdout=sp.PIPE)
    try:
        for key in keys:
            proc.stdin.write((key+"\n").encode("ascii"))
            proc.stdin.flush()
            header=proc.stdout.readline().decode("ascii").split()
            assert len(header)==3 and header[0]==key,header
            name,kind,n=header
            body=proc.stdout.read(int(n))
            assert len(body)==int(n) and proc.stdout.read(1)==b"\n"
            assert hashlib.sha1((kind+" "+n+"\0").encode("ascii")+body).hexdigest()==key
            yield key,kind,body
    finally:
        proc.stdin.close()
        proc.stdout.close()
        assert proc.wait()==0


def tree(ref):
    obj={}
    for row in git("ls-tree","-r","-z",ref).split(b"\0"):
        if not row:
            continue
        prefix,key=row.split(b"\t",1)
        mode,typ,ident=prefix.decode().split()
        assert typ=="blob" and key.decode()not in obj
        obj[key.decode()]=ident
    return obj


def verify(ref,deep=False):
    assert __debug__ and (ref=="HEAD"or re.fullmatch("[0-9a-f]{40}",ref))
    rev=git("rev-parse","--verify",ref+"^{commit}").decode().strip()
    tmp=tree(rev)
    frozen="RESEARCH.R36B.md"
    assert tmp[frozen]==git("rev-parse",FIRST+":"+frozen).decode().strip()
    interior=set(tmp)
    for path in tmp:
        interior.update(str(p)for p in PurePosixPath(path).parents)
    touched={k for k in tmp if k.startswith((R,CODE)) or k in CENTERS or
             (k.startswith(NOTE)and k[len(NOTE):] >= "2026-12-26.md")}
    keys=sorted({tmp[k]for k in touched})
    content={k:x for k,typ,x in blobs(keys)}
    text=lambda k:content[tmp[k]].decode("utf-8-sig")
    release=json.loads(text(R+"releases.json"))
    old=json.loads(text(R+"inventory.json"))
    assert not old["exceptions"] and len(old["refs"])==9
    assert len(release)==6 and len({r["tag"]for r in release})==3
    assert sum(r["checks"]for r in release)==850
    assert len(list(csv.DictReader(io.StringIO(text(R+"events.csv")))))==old["unique_objects"]["commit"]
    size=Counter()
    count=Counter()
    links=0
    missed=[]
    graphs={}
    hashes={}
    for k in sorted(touched):
        ext=PurePosixPath(k).suffix
        raw=content[tmp[k]]
        s=text(k)
        if k.startswith((R,CODE)):
            count[ext]+=1
            size[ext]+=len(raw)
            hashes[k]=hashlib.sha256(raw).hexdigest()
        if ext==".md":
            for match in re.findall(r"\]\(([^)\s]+)\)",s):
                if match.startswith(("#","https://","http://","mailto:")):
                    continue
                target=urllib.parse.unquote(match.split("#")[0])
                p=posixpath.normpath(posixpath.join(posixpath.dirname(k),target))
                if p not in interior:
                    missed.append((k,match))
                links+=1
        elif ext==".py":
            ast.parse(s,filename=k)
        elif ext==".svg":
            doc=ET.fromstring(raw)
            assert doc.tag.endswith("svg")and not any(v.tag.endswith("script")for v in doc.iter())
        elif ext==".csv":
            rows=csv.reader(io.StringIO(s))
            h=next(rows)
            assert len(h) and all(len(row)==len(h)for row in rows),k
        elif ext==".json":
            doc=json.loads(s)
            if isinstance(doc,dict)and doc and all(isinstance(v,dict)and "out" in v and "after"in v for v in doc.values()):
                jobs=len(doc)
                outputs=[x for v in doc.values()for x in v["out"]]
                assert len(outputs)==len(set(outputs))and all(not PurePosixPath(k).is_absolute()for k in outputs)
                graphs[PurePosixPath(k).stem]=[jobs,len(outputs)]
    if missed:
        raise ValueError(("missing links",len(missed),missed[:25]))
    figures=json.loads(text(R+"figure_inputs.json"))
    for part in ("inputs","figures"):
        for path,h in figures[part].items():
            assert hashes[R+path]==h
    for path,h in figures["code"].items():
        assert hashlib.sha256(git("show",rev+":"+path)).hexdigest()==h
    commits=[]
    entries=git("log","--reverse","--format=%H%x09%s",FIRST+".."+rev).decode().splitlines()
    log="\n".join(text(k)for k in sorted(touched)if k.startswith(NOTE))
    ledger=text(R+"README.md")
    for r in entries:
        key,title=r.split("\t",1)
        event=title.split(" ")[0]
        assert TAG.fullmatch(event) and event not in commits,(key,title)
        n=len(re.findall(r"^## "+event+r"　",log,re.M))
        rows=len(re.findall(r"^\*\*"+event+r"(?:\*\*| ·)",ledger,re.M))
        assert n==rows==1,(event,n,rows)
        commits.append(event)
    assert set(commits)==set(re.findall(r"^## (AS-R38[A-Z]+\d+)　",log,re.M))
    report=dict(snapshot=rev,tree=git("rev-parse",rev+"^{tree}").decode().strip(),
       base=FIRST,files=len(tmp),r38_extensions=dict(count),r38_bytes=dict(size),
       frozen_R36B_blob=tmp[frozen],round_commits=len(commits),log_events=len(commits),
       local_links=links,files_in_check=len(touched),graphs=graphs,
       releases=len({r["tag"]for r in release}),release_assets=len(release),
       historical_checks=sum(r["checks"]for r in release),objects_full=False)
    if deep:
        refs=[rev,*old["refs"].values()]
        all_keys=sorted(set(git("rev-list","--objects","--no-object-names",*refs).decode().splitlines()))
        kinds,totals=Counter(),Counter()
        for key,kind,raw in blobs(all_keys):
            kinds[kind]+=1
            totals[kind]+=len(raw)
        assert kinds["commit"]==len(commits)+old["unique_objects"]["commit"]
        report.update(objects_full=True,objects=dict(kinds),bytes=dict(totals),
                   object_list=hashlib.sha256(("\n".join(all_keys)+"\n").encode("ascii")).hexdigest())
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ref",nargs="?",default="HEAD",help="Commit ID or HEAD in a full restored clone")
    parser.add_argument("--all-objects",action="store_true",help="Include the nine original references")
    a=parser.parse_args()
    print(json.dumps(verify(a.ref,a.all_objects),ensure_ascii=False,sort_keys=True,indent=2))
