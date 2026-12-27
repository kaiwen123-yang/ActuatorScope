"""Read-only D57 queue status, actual finish times and a separate throughput estimate, in Beijing time."""
from pathlib import Path
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import subprocess as sp
import sys
import time
from audit_queue39 import activity,OLDER

BJ=dt.timezone(dt.timedelta(hours=8))
FMT="%Y-%m-%d %H:%M:%S"


def timestamp(seconds):
    return dt.datetime.fromtimestamp(seconds,BJ).strftime(FMT)if seconds is not None else ""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb")as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def estimated_end(records,n,now):
    # Only a rough stage estimate, never a stop instruction. Do not extrapolate from a single job.
    complete=len(records)
    if complete<3 or complete>=n:
        return None
    ordered=sorted(records,key=lambda x:x["end"])
    spans=[v["end"]-v["start"]for v in ordered]
    if any(d<0 for d in spans):
        return None
    start=min(v["start"]for v in ordered)
    end=ordered[-1]["end"]
    if end<=start or now-end>max(30.,2.5*max(spans)):
        return None
    # Completed wall time already includes overlapped work. Endpoints of very unequal stages are unstable.
    duration=(end-start)/complete
    if complete>12:
        middle=ordered[-13]["end"]
        duration=.5*(duration+(end-middle)/12.)
    return max(now,end+duration*(n-complete))


def make_row(category,name,status,successful,expected,begin,end,eta=None,reason=""):
    return dict(kind=category,name=name,status=status,success=successful,expected=expected,
          started_BJT=timestamp(begin),finished_BJT=timestamp(end),estimate_BJT=timestamp(eta),
          elapsed_sec=round(end-begin,2)if begin is not None and end is not None else "",details=reason)


def graph(base,name,now):
    state=base/"state"
    p=state/(name+".graph.json")
    q=state/(name+".report.json")
    if not p.exists():
        return make_row("graph",name,"waiting",0,"",None,None)
    jobs=read(p)
    report=read(q)if q.is_file()else None
    initial=p.stat().st_mtime
    collected={}
    errors=[]
    for tag in jobs:
        if not re.fullmatch(r"\w+",tag):
            raise ValueError("invalid task name")
        f=state/(name+"_"+tag+".json")
        if not f.exists():
            continue
        obj=read(f)
        if obj["job"]!=tag or obj["recipe"]!=jobs[tag] or obj["end"]<obj["start"]:
            errors.append("receipt "+tag)
        if report is not None and report.get("tickets",{}).get(tag)!=digest(f):
            errors.append("ticket "+tag)
        collected[tag]=obj
    begin=min((x["start"]for x in collected.values()),default=initial)
    note=[]
    eta=None
    end=None
    status=activity(state/(name+".lock"))
    if report is None:
        if status=="running":
            eta=estimated_end(list(collected.values()),len(jobs),now)
    else:
        if report.get("graph")!=name or report.get("sha")!=digest(p):
            errors.append("graph")
        if report["success"]!=len(collected)or set(report["tickets"])!=set(collected):
            errors.append("count")
        bad=report["failed"]
        blocked=report["blocked"]
        if bad or blocked:
            status="failed"
            note.append(f"failed={len(bad)} blocked={len(blocked)}")
            end=q.stat().st_mtime
        elif len(jobs)==len(collected):
            status="complete"
            end=max(x["end"]for x in collected.values())
        else:
            errors.append("unfinished report")
        if name in OLDER:
            note.append("replaced by "+OLDER[name])
            status="superseded"
    if errors:
        status="review"
        note+=errors[:3]
        end=None
        eta=None
    return make_row("graph",name,status,len(collected),len(jobs),begin,end,eta," ".join(note))


def sessions(base):
    try:
        proc=sp.run(["tmux","list-sessions","-F","#S"],capture_output=True,text=True)
        active=set(proc.stdout.splitlines())if proc.returncode==0 else set()
    except FileNotFoundError:
        active=set()
    for f in sorted(base.glob("*.sh")):
        tag=f.stem
        logfile=base/"logs"/(tag+".log")
        rc=base/"state"/(tag+".rc")
        live="as39-"+tag in active
        if not logfile.exists()and not rc.exists()and not live:
            continue
        begin=None
        end=None
        if logfile.exists():
            with logfile.open("r",encoding="utf-8",errors="replace")as stream:
                first=stream.readline(128).strip()
            try:
                value=dt.datetime.fromisoformat(first)
                if value.tzinfo is not None:
                    begin=value.timestamp()
            except ValueError:
                pass
        note=""
        if rc.is_file()and rc.stat().st_size:
            code=int(rc.read_text())
            end=rc.stat().st_mtime
            status="complete"if code==0 else"failed"
            note=f"return={code}"
        else:
            status="running"if live else"unconfirmed"
        yield make_row("wrapper",tag,status,int(status=="complete"),1,begin,end,None,note)


def timeline(base,mode="all",names=(),now=None):
    if now is None:
        now=time.time()
    rows=[]
    if mode!="wrapper":
        states=base/"state"
        if names and mode=="graph":
            targets=names
        else:
            targets=sorted(p.name[:-11]for p in states.glob("*.graph.json"))
        for name in targets:
            if not names or name in names:
                rows.append(graph(base,name,now))
    if mode!="graph":
        rows.extend(q for q in sessions(base)if not names or q["name"]in names)
    return sorted(rows,key=lambda x:(x["finished_BJT"]or"9999",x["started_BJT"],x["name"]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=os.environ.get("RUN"))
    p.add_argument("--kind",choices=("wrapper","graph","all"),default="all")
    p.add_argument("--day",help="calendar date YYYY-MM-DD in Beijing, by actual finish")
    p.add_argument("--open",action="store_true",help="only rows that have no confirmed end")
    p.add_argument("--format",choices=("text","csv","json"),default="text")
    p.add_argument("--last",type=int,default=0)
    p.add_argument("names",nargs="*")
    a=p.parse_args()
    if not a.run or not (a.run/"r39/state").is_dir():
        p.error("use the existing controlled RUN directory")
    if a.last<0 or any(not re.fullmatch(r"[A-Za-z0-9_-]+",n)for n in a.names):
        p.error("invalid count or name")
    if a.day and a.open:
        p.error("--day is by confirmed finish and cannot be combined with --open")
    rows=timeline(a.run.resolve()/"r39",a.kind,a.names)
    if a.day:
        day=dt.date.fromisoformat(a.day).isoformat()
        rows=[q for q in rows if q["finished_BJT"][:10]==day]
    if a.open:
        rows=[q for q in rows if not q["finished_BJT"]]
    if a.last:
        rows=rows[-a.last:]
    if a.format=="json":
        print(json.dumps(rows,ensure_ascii=False,indent=2))
    elif a.format=="csv":
        fields=list(make_row("graph","","",0,0,None,None))
        out=csv.DictWriter(sys.stdout,fieldnames=fields,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    else:
        print("Beijing UTC+8 | completion from signed job or wrapper exit | estimate only for running graph")
        for z in rows:
            end=z["finished_BJT"]or ("est. "+z["estimate_BJT"]if z["estimate_BJT"]else"pending")
            print(f"{z['kind']:7} {z['name']:32} {z['status']:12} {str(z['success'])+'/'+str(z['expected']):>10}  {end}  {z['details']}".rstrip())
    return 2 if any(q["status"]=="review"for q in rows)else 0


if __name__=="__main__":
    sys.exit(main())
