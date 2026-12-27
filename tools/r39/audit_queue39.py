"""Audit, never start, the signed tasks from a controlled R39 run. Python 3.11+."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import sys
import collections

CODE=Path(__file__).resolve().parents[2]
OLDER={"pilots":"pilots2","reveal":"reveal2","phasefirst":"phasefirst2"}
EXPECTED=("bank","reveal2","sample","teacher","pilots2","learning","forecast","closed","probe_inputs",
    "active","active_scores","lawdata","forcefit6101","forcefit6102","forcefit6103","lawtest",
    "arm39","omx","quiet","coverage","raydata","rays","dualsplit","dualtree","dualtotals",
    "freefit","freeeval","coupling","noisefloor","noisetotals")
assert __debug__


def read(path):
    return json.loads(path.read_text())


def digest(f):
    with f.open("rb")as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


def inside(root,key):
    f=root/key
    if not f.is_file()or not f.resolve().is_relative_to(root):
        raise FileNotFoundError(str(key))
    return f


def activity(lock):
    # Linux flock is held over the lifetime of jobs39.run. Never take or release that lock.
    try:
        st=lock.stat()
        key=(os.major(st.st_dev),os.minor(st.st_dev),st.st_ino)
        for line in Path("/proc/locks").read_text().splitlines():
            parts=line.split()
            if len(parts)<6 or parts[1]!="FLOCK"or parts[3]!="WRITE":
                continue
            a,b,c=parts[5].split(":")
            if (int(a,16),int(b,16),int(c))==key:
                return "running"
        return "unfinished"
    except (OSError,ValueError):
        return "unconfirmed"


def snapshot(base,expected,contents):
    state=base/"state"
    logs=base/"logs"
    assert base.name=="r39"and state.is_dir() and logs.is_dir()
    hashes={}
    check=collections.defaultdict(list)
    outputs={}
    edges=0
    graphs={}
    jobs=0
    known={}
    def verify(f,correct):
        if f not in hashes:
            hashes[f]=digest(f)
        if hashes[f]!=correct:
            raise ValueError("hash mismatch "+f.name)
    def sizes(targets):
        return sum((base/p).stat().st_size for p in targets)
    for name in expected:
        graph=state/(name+".graph.json")
        current=dict(signed=0,expected=0,edges=0,files=0,bytes=0,status="waiting")
        graphs[name]=current
        if not graph.is_file():
            continue
        cells=read(graph)
        final=state/(name+".report.json")
        closing=read(final)if final.is_file()else None
        heads={}
        for key,record in cells.items():
            assert re.fullmatch("[a-zA-Z0-9_]+",key)
            f=state/(name+"_"+key+".json")
            if f.is_file():
                heads[key]=read(f),digest(f)
        current.update(expected=len(cells),signed=len(heads),edges=sum(len(x["deps"])for x in cells.values()),
            status=activity(state/(name+".lock"))if closing is None else "signed")
        for k,r in cells.items():
            assert set(r["deps"])<=set(cells)
            for path in r["outputs"]:
                if path in outputs:
                    check[name].append("nonunique target "+path)
                outputs[path]=(name,k)
            if k not in heads:
                continue
            try:
                rec,stamp=heads[k]
                assert rec["job"]==k and r==rec["recipe"],"recipe"
                assert set(rec["files"])==set(r["outputs"]),"target paths"
                assert rec["parents"]=={dep:heads[dep][1]for dep in r["deps"]},"dependency hash"
                assert rec["start"]<=rec["end"] and all(heads[q][0]["end"]<=rec["start"]for q in r["deps"]),"sequence"
                verify(inside(logs,rec["log"]),rec["log_sha"])
                for path,sha in r["code"].items():
                    verify(inside(CODE,path),sha)
                for path,sha in {**r["inputs"],**rec["files"]}.items():
                    path0=inside(base,path)
                    if contents:
                        verify(path0,sha)
                current["bytes"]+=sizes(rec["files"])
                current["files"]+=len(rec["files"])
                jobs+=1
                edges+=len(r["deps"])
                known[name,k]=rec
            except (OSError,AssertionError,KeyError,ValueError)as exc:
                check[name].append(k+" "+str(exc))
        if closing is not None:
            try:
                assert closing["graph"]==name and closing["sha"]==digest(graph),"graph signature"
                assert not closing["blocked"]and not closing["failed"],"failed jobs"
                assert closing["success"]==len(cells)==len(heads),"signed versus expected"
                assert closing["tickets"]=={k:v[1]for k,v in heads.items()},"ticket manifest"
                assert all(closing[k]==current[k]for k in ("edges","bytes","files")),"accounting"
                current["signature"]=digest(final)
            except (AssertionError,KeyError)as exc:
                check[name].append(str(exc))
        if check.get(name):
            current["status"]="review"
    linked=0
    for (name,k),r in known.items():
        for art,sha in r["recipe"]["inputs"].items():
            if art in outputs:
                source=outputs[art]
                if source not in known or known[source]["files"].get(art)!=sha or known[source]["end"]>r["start"]:
                    check[name].append("upstream "+art)
                    graphs[name]["status"]="review"
                linked+=1
    old={}
    for name,successor in OLDER.items():
        f=state/(name+".report.json")
        if f.exists():
            z=read(f)
            old[name]=dict(replacement=successor,signed=z["success"],failed=len(z["failed"]),
                blocked=len(z["blocked"]),report=digest(f))
    attempts={f.stem:int(f.read_text())for f in state.glob("*.rc")if f.stat().st_size and int(f.read_text())!=0}
    failed=sorted(logs.glob("*.failed.json"))
    return dict(graphs=graphs,errors=dict(check),registered=len(graphs),jobs=jobs,edges=edges,
                signed_graphs=sum(r["status"]=="signed"for r in graphs.values()),
                bytes=sum(z["bytes"]for z in graphs.values()),files=sum(z["files"]for z in graphs.values()),
                explicit_cross_inputs=linked,contents=contents,retired=old,
                failed_attempts=len(failed),nonzero_commands=attempts,
                status="review"if check else "signed"if all(a["status"]=="signed"for a in graphs.values())else "pending")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,default=os.environ.get("RUN"))
    ap.add_argument("--contents",action="store_true",help="also hash every registered input and output")
    ap.add_argument("--strict",action="store_true",help="return 3 for a pending graph")
    ap.add_argument("--json",action="store_true")
    ap.add_argument("graphs",nargs="*",help="default checks the registered list and any additional graph files")
    args=ap.parse_args()
    assert args.run
    base=args.run.resolve()/"r39"
    # A failed graph cannot be silently dropped before its designated successor has run.
    replacements=[v for k,v in OLDER.items() if (base/"state"/(k+".report.json")).is_file()]
    selected=args.graphs or list(dict.fromkeys([*EXPECTED,*replacements,*sorted(q.name[:-11]for q in (base/"state").glob("*.graph.json")
                                                 if q.name[:-11]not in OLDER)]))
    assert len(set(selected))==len(selected) and all(re.fullmatch("[a-zA-Z0-9_]+",g)and g not in OLDER for g in selected)
    x=snapshot(base,selected,args.contents)
    if args.json:
        print(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True))
    else:
        for k,q in x["graphs"].items():
            print(k,q["status"],f"{q['signed']}/{q['expected']}"if q["expected"]else "-",q["files"])
            for item in x["errors"].get(k,[])[:6]:
                print("  !",item)
        print(x["status"],x["signed_graphs"],"/",x["registered"],"graphs,",x["jobs"],"jobs,",
                x["files"],"files,",x["bytes"],"bytes,","full hashes"if args.contents else "metadata")
        print("prior failures and superseded graphs are listed separately in --json")
    return 2 if x["errors"]else 3 if args.strict and x["status"]=="pending"else 0


if __name__=="__main__":
    sys.exit(main())
