"""Causal B context for all development roots. Reads packets only."""
import json
from mx_dxdata import groups,SPLIT,BLOCK
from dx_online import *
DATAFILES=OBSFILES+("mx_dxdata.py",DIR/"dxfast/summary/done.json",DIR/"dxdata/summary/done.json")

def frame(raw,j):
    return {k:a[j] for k,a in raw.items()}

def work(g,out):
    folder=verify(DIR/"dxdata"/g,False)
    with np.load(folder/"packets.npz")as a:raw=subset(a)
    n=len(raw["q"]);rows=[]
    last=None
    for i in range(n):
        d=frame(raw,i)
        if last is None or not np.array_equal(last,d["q"]):
            last=d["q"]
            geo=Geometry(last);co=compile_geo(d)
        t=time.perf_counter()
        a=stream(d,co,geo)
        v,j=best_fit(a)
        p,h,f=branch(d,co,v,j,geo)
        rows.append(dict(**a,mode=np.asarray(j),theta=v,fit=f,sec=np.asarray(time.perf_counter()-t)))
        if i%32==31:print(g,i,flush=True)
    data=pack(rows)
    for k,x in data.items():assert np.isfinite(x).all(),k
    if g.startswith("check"):
        for k,x in data.items():
            if k!="sec":np.testing.assert_array_equal(x[3::7],x[6::7])
    save(out/"history.npz",**data)
    result(dict(group=g,n=n,ms=np.quantile(1000*data["sec"],[.5,.95]).tolist()))

def plan():
    for key in ("dxfast","dxdata"):verify_graph(key,True)
    jobs={g:Task("mx_dxobs.py",(g,),files=DATAFILES)for split in SPLIT for g in groups(split)}
    jobs["summary"]=Task("mx_dxobs.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]!="summary":work(sys.argv[1],Path(os.environ["MX_OUT"]))
    else:
        rows=[json.loads((dep(g)/"result.json").read_text()) for g in json.loads(os.environ["MX_DEPS"])]
        assert sum(r["n"] for r in rows)==11072
        result(dict(roots=list(SPLIT),histories=sum(r["n"]for r in rows),packets=14,
                    candidates=MODES,updates=UPDATE_STEPS,mechanical_refresh=5))
