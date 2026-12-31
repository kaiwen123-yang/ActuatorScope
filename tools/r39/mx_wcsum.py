"""Summarize independently generated development roots without opening the historical signed objects."""
from wc_execute import N,ROOTS,OBS,STEP,PRE,P,MODES,REPS,FILES,tag
from mx_flow import DIR,result,Task,verify
from qx_stats import export
from pathlib import Path
import json,os,numpy as np
GRAPHS=("wcfirst","wcsecond")
CONTROL=FILES+("mx_wcfirst.py","mx_wcsecond.py","wc_execute.py","qx_stats.py")
SOURCES=CONTROL+tuple(DIR/g/z/"done.json"for g in GRAPHS for z in ("summary",*[tag(k)for k in range(0,N,STEP)]))
def grouping():
    return (("all",slice(None)),("r31",slice(0,N)),("r32",slice(N,2*N)))
def run(out):
    stats=[];inputs=[]
    for r,g in zip(ROOTS,GRAPHS):
        p=verify(DIR/g/"summary")
        a=json.loads((p/"result.json").read_text());assert a["root"]==r
        stats.append(a)
        for j in range(0,N,STEP):
            q=verify(DIR/g/tag(j))
            with np.load(q/"estimates.npz")as f:inputs.append(dict(f))
    data={k:np.concatenate([s[k]for s in inputs])for k in inputs[0]}
    assert all(v.shape==(2*N,len(MODES),len(OBS))and np.isfinite(v).all()for v in data.values())
    value=data["delta"]
    gap=float(abs(value-data["extra"]+data["paid"]).max())
    assert gap<1.e-9 and abs(value[:,:,0]).max()<1.e-9 and abs(value[:,2]).max()<1.01e-7
    rows=[];events=[];intervals=[];samples=[];alerts=[]
    for group,I in grouping():
        for i,m in enumerate(MODES):
            for j,(n,noise)in enumerate(OBS):
                q={k:z[I,i,j]for k,z in data.items()}
                d=q["direct"].astype(int);a=q["selected"].astype(int)
                changed=(d!=a);prefix=(d//7!=a//7)if m!="immediate"else changed
                head=(d%7!=a%7)if m!="immediate"else np.zeros_like(changed)
                y=dict(group=group,method=m,packets=n,noise=noise,n=len(a))
                rows.append(dict(**y,**{k:v.mean()for k,v in q.items()if k not in ("direct","selected")}))
                events.append(dict(**y,chosen=int(changed.sum()),prefix=int(prefix.sum()),head=int(head.sum()),
                    only_head=int((head&~prefix).sum()),positive=int((q["delta"]>1.e-7).sum()),
                    fine_positive=int((q["delta_fine"]>1.e-7).sum()),fine_negative=int((q["delta_fine"]< -1.e-7).sum()),
                    total_positive=int((q["total_fine"]>1.e-7).sum()),trial_won=int((q["first"]>1.e-7).sum()),
                    trial_lost=int((q["first"]< -1.e-7).sum()),worst=q["delta_fine"].min(),best=q["delta_fine"].max()))
                if group=="all"and n==4 and noise==1 and m=="delayed":
                    for h in np.flatnonzero(changed):
                        alerts.append(dict(root=ROOTS[h//N],parent=int(h%N),direct=d[h],active=a[h],
                            **{k:float(q[k][h])for k in ("paid","extra","delta","delta_fine","first","draw32","total_fine")}))
    for j,(n,noise)in enumerate(OBS):
        if n==0:continue
        for method in ("delayed","immediate","delayed_minus_immediate"):
            for key in ("delta","delta_fine","first","draw32","paid","extra","total_fine","RMS","peak"):
                t=data[key]
                z=t[:,0,j]-t[:,1,j]if method=="delayed_minus_immediate"else t[:,MODES.index(method),j]
                samples.append(z);intervals.append(dict(method=method,packets=n,noise=noise,n=len(z),metric=key,value=z.mean()))
    rng=np.random.default_rng(62817)
    mat=np.stack(samples,1)/(2*N);x=[]
    for _ in range(32):
        w=np.hstack([rng.multinomial(N,np.full(N,1/N),size=500)for r in ROOTS])
        x.append(w@mat)
    for s,(a,b)in zip(intervals,np.quantile(np.vstack(x),[.025,.975],axis=0).T):
        s.update(low=a,high=b)
    for items,name in ((rows,"scores"),(events,"events"),(intervals,"intervals"),(stats,"runs")):
        export(out/(name+".csv"),items)
    if alerts:export(out/"changed.csv",alerts)
    result(dict(roots=ROOTS,n=2*N,branches=sum(x["branches"]for x in stats),counterfactuals=len(alerts),
        gap=gap,probability_error=max(x["max_error"]for x in stats),bootstrap=16000,replicas=REPS))
def plan():return {"summary":Task("mx_wcsum.py",files=SOURCES)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
