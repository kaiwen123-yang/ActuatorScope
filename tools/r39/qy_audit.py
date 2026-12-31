"""Recheck QX and QY tables without training. --private verifies every original D57 receipt."""
import csv,hashlib,json,sys,math,re,os
from pathlib import Path
from collections import Counter
TOP=Path(__file__).resolve().parents[2]
SRC=TOP/"tools/r39"
REP=TOP/"experiments/r39"
INDEX=REP/"qy_public.csv"
STAGES=REP/"qy_stages.csv"
GRAPHS={"qxmenu":144,"qxfit":15,"qxcross":144,"qxarena":168,"qxdelta":1,"qxscore":2,
    "qxearly":288,"qxsense":288,"qxclock":1,"qxjoin":1,"qymenu":144,"qyfit":12,"qyarena":168,
    "qyscore":1,"qyfast":1,"qydecomp":1,"qyfactor":37,"qygpu":1,"qyrepeat":25}
def csv_rows(p):
    with p.open(encoding="utf8")as f:return list(csv.DictReader(f))
def dump(p,rows):
    with p.open("x",newline="",encoding="utf8")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def public_files():
    progs=sorted(p for p in SRC.glob("*.py")if re.match(r"(?:mx_)?q[xy]",p.name))
    tables=sorted(p for p in REP.glob("q[xy]_*")if p.suffix in (".csv",".json")and p not in (INDEX,STAGES))
    return progs+tables
def describe(files):
    return [dict(file=f.relative_to(TOP).as_posix(),size=str(f.stat().st_size),sha256=sha(f))for f in files]
def private():
    from mx_flow import DIR,verify_graph,verify,digest
    rows=[];hashes=set()
    for g,n in GRAPHS.items():
        verify_graph(g,True)
        x=sorted(DIR.glob(g+".wrapper.??????.exit"))
        assert len(x)==1 and int(x[0].read_text())==0
        a=json.loads((DIR/g/"manifest.json").read_text());assert len(a["spec"])==n
        stamps=[];sizes=[];starts=[];ends=[]
        for k,t in a["spec"].items():
            p=DIR/g/k;r=json.loads((p/"done.json").read_text())
            assert r["exit"]==0 and Path(r["command"][2]).name==t["script"]
            assert list(map(str,t["args"]))==r["command"][3:]
            assert r==json.loads((p/r["attempt"]/"exit.json").read_text())
            assert (p/r["attempt"]/"log").exists()
            starts.append(r["started"]);ends.append(r["ended"])
            stamps.append((k,digest(p/"done.json")))
            for name,(length,h)in r["files"].items():sizes.append(length);hashes.add(h)
            if g in ("qxfit","qyfit"):
                z=json.loads((verify(p,False)/"result.json").read_text())
                assert z["parents"]==360 and z["prefix_gap"]<1.e-6 and z["steps"]==1800
        value=hashlib.sha256(json.dumps(sorted(stamps),sort_keys=True).encode()).hexdigest()
        rows.append(dict(graph=g,n=str(n),files=str(len(sizes)),bytes=str(sum(sizes)),start=min(starts),
                         end=max(ends),receipt_sha256=value))
    for a in ("qx_queue","qy_queue","qy_extra"):
        exits=list((DIR/a).glob("*.exit"));assert len(exits)==(2 if a=="qx_queue"else 1)
        assert all(int(x.read_text())==0 for x in exits)
    assert all(sha(p)in hashes for p in public_files()if p.suffix!=".py")
    return rows
def public():
    idx=csv_rows(INDEX);assert describe(public_files())==idx
    stage=csv_rows(STAGES)
    assert {s["graph"]:int(s["n"])for s in stage}==GRAPHS
    get=lambda key:csv_rows(REP/(key+".csv"))
    obj=lambda key:json.loads((REP/(key+".json")).read_text())
    totals=sum(len(get(Path(x["file"]).stem))for x in idx if x["file"].endswith(".csv"))
    for data in ["qx_main","qx_timing","qx_sense","qy_joint","qy_factor"]:
        rows=get(data+"_control")
        for a in rows:
            n=int(a["n"]);assert 0<=int(a["large"])<=int(a["joint"])<=int(a["task"])<=n
            assert 0<=int(a["over5"])<=n
            if a["group"]!="all":continue
            for groups in (("r51","r52")if data=="qy_joint"else ("r31","r32"),("fit_family","new_family")):
                b=[q for q in rows if q["method"]==a["method"] and q["group"]in groups]
                assert len(b)==2
                for k in ("n","task","joint","large","over5"):
                    assert int(a[k])==sum(int(q[k])for q in b)
    for tag in ("qx_main","qy_joint","qx_timing"):
        for x in get(tag+"_coverage"):
            assert int(x["large"])<=int(x["joint"])<=int(x["task"])<=int(x["n"])
    for k in ("qx_clock","qy_fast","qy_gpu"):
        key={"qx_clock":"qx","qy_fast":"qy","qy_gpu":"qy_gpu"}[k]
        summary=get(key+"_totals");rows=get(key+"_systems")
        assert len(rows)==48 and len(summary)==2
        for a in summary:
            b=[q for q in rows if a["arms"]==q["arms"]]
            assert len({(q["root"],q["parent"])for q in b})==len(b)==24
            for j in ("active","ready","task","joint","large","misses","over5"):
                assert int(a[j])==sum(int(q[j])for q in b)
        result=obj(k+"_result");assert result["checked"]==sum(int(t["misses"])==0 for t in rows)
        assert result["gap"]<1.e-7
    assert obj("qy_gpu_result")["cpu"]["changed"]==0
    a=get("qy_gpu_systems");b=get("qy_systems")
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ("root","parent","arms","chosen"))
    assert obj("qy_repeat_result")["matched"]==48 and obj("qy_repeat_result")["max_gap"]<1.e-7
    for x in get("qy_repeat"):
        assert int(x["large"])<=int(x["joint"])<=int(x["four"])<=int(x["first_joint"])==3
    for v in get("qy_energies"):
        assert abs(float(v["common_mrad2"])+float(v["specific_mrad2"])-float(v["total_mrad2"]))<1.e-10
    assert obj("qy_factor_result")["matched_picks"]==2592 and len(get("qy_changes"))==12
    for p in REP.glob("q[xy]_*.md"):
        for t in re.findall(r"\]\(([^)]+)\)",p.read_text()):
            if t.startswith(("https:","#")):continue
            assert (p.parent/t.split("#")[0]).is_file(),(p.name,t)
    print(json.dumps(dict(graphs=len(stage),signed=sum(GRAPHS.values()),files=sum(int(v["files"])for v in stage),
         logical_bytes=sum(int(v["bytes"])for v in stage),public_index=len(idx),csv_data_rows=totals,
         training_runs=GRAPHS["qxfit"]+GRAPHS["qyfit"],training_steps=1800*(GRAPHS["qxfit"]+GRAPHS["qyfit"]))))
if __name__=="__main__":
    assert __debug__ and sys.argv[1:]in ([],["--private"],["--freeze"])
    if len(sys.argv)>1:
        rows=private()
        if sys.argv[1]=="--freeze":
            assert not INDEX.exists()and not STAGES.exists()
            dump(INDEX,describe(public_files()));dump(STAGES,rows)
        else:assert rows==csv_rows(STAGES)
    public()
