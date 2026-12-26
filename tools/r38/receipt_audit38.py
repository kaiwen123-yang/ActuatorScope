"""Verify the listed DAG receipts without launching a dispatcher or re-running a job."""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/"experiments/r38"
SRC=ROOT/"tools/r38"
D=Path(os.environ["RUN"]).resolve()/"r38"


def digest(path):
    with path.open("rb")as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def is_graph(g):
    return isinstance(g,dict) and g and all(isinstance(x,dict)and
        {"args","sources","out","after","cpu","gpu","ram","disk"}<=x.keys() for x in g.values())


def inventory():
    known={}
    for f in sorted(DOC.glob("*.json")):
        g=read(f)
        if is_graph(g):
            known[f.stem]=g
    return known


def under(place,rel):
    f=(place/rel).resolve()
    assert f.is_relative_to(place.resolve()) and not Path(rel).is_absolute()
    return f


def report(fast=False):
    assert __debug__
    dispatcher=digest(SRC/"queue38.py")
    graph=inventory()
    stages={}
    traces=[]
    unique=Counter()
    left={}
    source={}
    issues=[]
    for label,g in graph.items():
        place=D/("memory/state"if label.startswith("memory_")else "state")
        sign=digest(DOC/(label+".json"))
        state=Counter()
        edge=0
        volume=0
        count=0
        history=[]
        sched=Counter()
        committed=Counter()
        for key,task in g.items():
            q=under(place,key+".json")
            if not q.is_file():
                state["absent"]+=1
                continue
            receipt=read(q)
            mode=receipt["status"]
            state[mode]+=1
            if mode!="ok":
                continue
            guards=dict(action=receipt["job"]==task,successful=receipt["rc"]==0,graph=receipt["graph"]==sign,
                sources=set(task["sources"])==set(receipt["source"]),order=receipt["start"]<=receipt["end"],
                outputs=set(task["out"])==set(receipt["out"]),edges=set(task["after"])==set(receipt["inputs"]))
            for field,good in guards.items():
                if not good:
                    issues.append((label,key,field))
            sched[receipt.get("dispatcher","not_recorded")]+=1
            committed[receipt["revision"]]+=1
            history.append((receipt["start"],receipt["end"]))
            for fil,dig in receipt["source"].items():
                if fil not in source:
                    source[fil]=digest(under(SRC,fil))
                if dig!=source[fil]:
                    issues.append((label,key,"code",fil))
            for dep,x in receipt["inputs"].items():
                entry=under(place,dep+".json")
                if not entry.is_file()or digest(entry)!=x:
                    issues.append((label,key,"upstream",dep))
                    continue
                pre=read(entry)
                if pre["status"]!="ok"or pre["end"]>receipt["start"]:
                    issues.append((label,key,"time",dep))
                edge+=1
            for fil,x in receipt["out"].items():
                f=under(D,fil)
                if not f.is_file():
                    issues.append((label,key,"missing",fil))
                    continue
                if not fast and digest(f)!=x:
                    issues.append((label,key,"bytes",fil))
                unique[fil]+=1
                count+=1
                volume+=f.stat().st_size
            traces.append((label,key,digest(q)))
        stages[label]=dict(states=dict(state),registered=len(g),checked_files=count,links=edge,bytes=volume,
                same_scheduler=sched[dispatcher],dispatchers=dict(sched),assigned_revisions=dict(committed))
        if history:
            stages[label]["seconds"]=max(y for _,y in history)-min(x for x,_ in history)
        if state["ok"]!=len(g):
            left[label]=len(g)-state["ok"]
    previous=Counter()
    for folder in (D/"state",D/"memory/state"):
        for f in folder.glob("*.previous_*.json"):
            previous[read(f)["status"]]+=1
    codes=Counter()
    problems={}
    for f in sorted((D/"state").glob("*.rc")):
        raw=f.read_text().strip()
        codes[raw]+=1
        if raw!="0":
            problems[f.stem]=raw
    return dict(full_read=not fast,graphs=stages,graphs_count=len(stages),registered=sum(map(len,graph.values())),
       successful=len(traces),output_entries=sum(unique.values()),unique_paths=len(unique),repeated=sum(v>1 for v in unique.values()),
       upstream_links=sum(v["links"]for v in stages.values()),total_file_bytes=sum(v["bytes"]for v in stages.values()),
       digest_set=hashlib.sha256(json.dumps(sorted(traces)).encode()).hexdigest(),
       prior_receipts=dict(previous),wrapper_status=dict(codes),retained_nonzero=problems,unfinished=left,issues=issues)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--status",action="store_true",help="Do not hash large outputs")
    parser.add_argument("--json",action="store_true",help="Print structured report")
    args=parser.parse_args()
    result=report(args.status)
    if args.json:
        print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2))
    else:
        for k,r in result["graphs"].items():
            print(k,r["states"],r["checked_files"],r["links"],r["same_scheduler"])
        print({k:v for k,v in result.items()if k not in ("graphs","issues")})
        print("issues",len(result["issues"]),result["issues"][:12])
    sys.exit(1 if result["issues"] or (result["unfinished"] and not args.status) else 0)
