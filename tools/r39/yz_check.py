"""Read-only validation of published Y evidence. The --freeze release path is exclusive and requires D57.
Usage from the repository root: python -B tools/r39/yz_check.py [--private|--completed|--freeze].
"""
import os,re,csv,sys,hashlib,json,math
from pathlib import Path
from collections import Counter
from yz_replay import order
from zz_audit import sha,show,save,manifest,canonical,TOP,REP,SRC,load
REG=tuple(REP/("yz_"+n+".csv")for n in ("index","stages","training","queues"))
FAULT={"yuvariance":(0,1,0,"assert Y.shape[1:]==(3,4)"),"yatangent":(0,1,0,"name 'spline' is not defined"),"yoplan":(47,1,1,"assert val.min()>.99999"),"yrprior":(1,1,1,"assert np.all((abs(a-b)")}
FITS={"ybfit":(33,2600),"ydfit":(33,2400),"yffit":(30,1800),"yjfit":(33,2400),"ynfit":(33,1950)}
BROKEN={"yaqueue_breakdown","yaqueue_geometry","yaqueue_limit"}|set(["yaqueue_currents","yaqueue_comparator","yaqueue_learnedcost","yaqueue_simplify","yaqueue_momentcontrol","yaqueue_boundprior","yaqueue_detect","yaqueue_watchbound"])
AUX={"yameter","yoexec"}
def programs():
    return sorted(x for x in SRC.glob("*.py")if re.match(r"(mx_)?y[a-z]",x.name))
def outputs():
    return sorted(x for x in REP.glob("y?_*")if x.suffix in (".csv",".json",".md",".svg")and x not in REG)
def files():return programs()+outputs()
def describe():
    data=[]
    for t in files():
        b=t.read_bytes().replace(b"\r\n",b"\n")
        data.append(dict(path=t.relative_to(TOP).as_posix(),size=len(b),sha256=sha(b)))
    return canonical(data)
def names():
    return {k.stem[3:]for k in programs()if k.name.startswith("mx_")and k.stem[3:]not in AUX}
def report(k):return load(REP/(k+".json"))
def table(k):return show(REP/(k+".csv"))
def match(k,**kwargs):
    q=[r for r in table(k)if all(r[n]==str(v)for n,v in kwargs.items())]
    assert len(q)==1,(k,kwargs,len(q))
    return q[0]
def counts(rows,key):return sum(int(a[key])for a in rows)
def hashref(p):
    return sha(p.read_bytes())if p.exists()else ""
def controlled(partial=False):
    from mx_flow import DIR,summary,verify,digest
    from ya_queue import location
    schedule=order();known=names()
    folders={t.parent.name for t in DIR.glob("y*/manifest.json")}
    if not partial:assert folders==known,(folders-known,known-folders)
    assert not folders-known
    stages=[];trained=[];signed=set()
    for g in sorted(folders):
        parent=DIR/g;v=summary(parent)
        if partial and v["state"]not in ("complete","failed"):continue
        wrappers=list(DIR.glob(g+".wrapper.??????.exit"))
        if partial and (not wrappers or not wrappers[0].stat().st_size):continue
        assert len(wrappers)==1 and int(wrappers[0].read_text())==int(g in FAULT),g
        record=parent/"manifest.json";m=load(record)
        assert not v["running"]and v["waiting"]==0 and v["total"]==len(m["spec"])
        if g in FAULT:
            assert v["state"]=="failed"and(v["done"],len(v["failed"]),len(v["blocked"]))==FAULT[g][:3],g
        else:assert v["state"]=="complete"and not v["failed"]and not v["blocked"],g
        deps=set()
        for path,key in m["inputs"].items():
            p=Path(path)
            assert digest(p)==key,(g,p.name)
            if p.is_relative_to(DIR)and p.relative_to(DIR).parts[0]in known:
                deps.add(p.relative_to(DIR).parts[0])
        if g in schedule:assert deps<=schedule[g],(g,deps-schedule[g])
        outputs1=[];errors=[];sizes=[];starts=[];ends=[]
        for node,job in m["spec"].items():
            p=parent/node
            if node in v["blocked"]:
                assert set(job["deps"])&(set(v["failed"])|set(v["blocked"]))
                assert not (p/"done.json").exists()
                continue
            if node in v["failed"]:
                assert not (p/"done.json").exists()
                h=sorted(p.glob("run*/exit.json"))[-1];x=load(h)
                assert x["exit"]and FAULT[g][-1]in(h.parent/"log").read_text(errors="replace")
                errors.append((node,digest(h),digest(h.parent/"log")))
            else:
                h=p/"done.json";x=load(h);ready=verify(p)
                assert (ready/"result.json").exists()
                outputs1.append((node,digest(h)))
                for size,key in x["files"].values():
                    sizes.append(size)
                    if g not in FAULT:signed.add(key)
                if g in FITS and node!="summary":
                    t=load(ready/"result.json")
                    assert check_fit(g,t,ready)
                    trained.append(dict(graph=g,task=node,stage="fit",steps=t["steps"],
                            receipt=digest(h)))
            assert load(p/x["attempt"]/"exit.json")==x
            assert (p/x["attempt"]/"log").is_file()
            assert Path(x["command"][2]).name==job["script"]and x["command"][3:]==list(map(str,job["args"]))
            assert x["deps"]=={key:digest(parent/key/"done.json")for key in job["deps"]}
            starts.append(x["started"]);ends.append(x["ended"])
        assert len(outputs1)==v["done"]and len(outputs1)+len(errors)+len(v["blocked"])==v["total"]
        stages.append(dict(graph=g,state=v["state"],usage="excluded"if g in FAULT else "signed",
            total=v["total"],signed=v["done"],failed=len(errors),blocked=len(v["blocked"]),outputs=len(sizes),
            bytes=sum(sizes),start=min(starts),end=max(ends),requires="|".join(sorted(deps)),input_sha=digest(record),
            receipts_sha=manifest(outputs1),errors_sha=manifest(errors)))
    queues=[]
    for p in sorted(DIR.glob("yaqueue_*")):
        done=p/"exit"
        if partial and (not done.is_file()or not done.stat().st_size):continue
        code=int(done.read_text())
        assert code==int(p.name in BROKEN),p.name
        plan=p/"plan.json";r=load(plan);entry=load(p/"upstream.json")
        for f,t in entry["files"].items():
            original=SRC/f
            if not original.is_file():
                assert code and f in ("mx_ycref.py","mx_yograde.py","mx_yrretrospective.py"),(p.name,f)
                original=p/("source_"+f+".failed")
            assert digest(original)==t,(p.name,f)
        parents=entry["wait"]
        if not code:
            assert set(r)<=set(schedule)
            assert all(int((location(q)[0]/"exit").read_text())==0 for q in parents)
        queues.append(dict(queue=p.name,exit=code,graphs="|".join(r),parents="|".join(parents),
           log=digest(p/"log"),plan=digest(plan),upstream=digest(p/"upstream.json")))
    if not partial:
        assert {r["queue"]for r in queues if r["exit"]}==BROKEN
        called=Counter(g for r in queues if not r["exit"]for g in r["graphs"].split("|")if g)
        assert set(called)==set(schedule)and set(called.values())=={1},called
        stale=[f.name for f in outputs()if f.suffix in (".csv",".json")and digest(f)not in signed]
        assert not stale,stale
    return canonical(stages),canonical(trained),canonical(queues)
def check_fit(g,t,p):
    return t["steps"]==FITS[g][1]and any((p/f).exists()for f in ("loss.npz","trace.npz"))
def check_files(snapshot):
    n=0
    for p in files():
        if p.suffix==".py":compile(p.read_bytes(),str(p),"exec")
        if p.suffix==".md":
            for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf8")):
                if link.startswith(("https:","#")):continue
                target=(p.parent/link.split("#")[0]).resolve()
                assert target.is_file()or(snapshot and target in REG),(p.name,link)
        elif p.suffix==".json":assert load(p)
        elif p.suffix==".csv":
            v=show(p);n+=len(v);assert v
            for a in v:
                assert None not in a and None not in a.values(),p
                assert all(b.lower()not in ("nan","inf","-inf","infinity")for b in a.values()),p
    return n
def summarize(stages,training,queues,entries,n):
    assert set(order())|set(FAULT)==names()
    assert {a["graph"]for a in stages}==names()
    assert {a["graph"]for a in stages if a["state"]=="failed"}==set(FAULT)
    assert {a["queue"]for a in queues if int(a["exit"])}==BROKEN
    for a in stages:
        k=a["graph"]
        assert int(a["total"])==sum(int(a[v])for v in ("signed","failed","blocked"))
        if k in FAULT:assert tuple(int(a[v])for v in ("signed","failed","blocked"))==FAULT[k][:3]
        else:assert set(a["requires"].split("|"))-{""}<=order()[k]
    for k,(size,steps)in FITS.items():
        x=[v for v in training if v["graph"]==k]
        assert len(x)==size and len({v["task"]for v in x})==size and counts(x,"steps")==steps*size
    return dict(graphs=len(stages),complete=sum(a["state"]=="complete"for a in stages),
      **{k:counts(stages,k)for k in ("total","signed","failed","blocked","outputs","bytes")},
      files=len(entries),rows=n,runs=len(training),steps=counts(training,"steps"),queues=len(queues),queue_errors=len(BROKEN))
def public(snapshot=None):
    data=tuple(show(p)for p in REG)if snapshot is None else snapshot
    entries,stages,training,queues=data
    assert entries==describe(),"public files differ from signed manifest"
    from yz_claims import check
    check()
    print(json.dumps(summarize(stages,training,queues,entries,check_files(snapshot is not None))))
def main(mode):
    assert __debug__
    if mode=="--completed":
        x=controlled(True);print(json.dumps([len(q)for q in x]));return
    if mode in ("--private","--freeze"):
        x=controlled()
        if mode=="--freeze":
            assert not any(k.exists()for k in REG)
            data=(describe(),*x)
            public(data)
            for p,t in zip(REG,data):save(p,t)
        else:assert x==tuple(show(v)for v in REG[1:])
    assert mode in ("--freeze","--private","public")
    public()
if __name__=="__main__":main(sys.argv[1]if len(sys.argv)>1 else "public")
