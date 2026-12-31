"""Apply the fixed two-law controller with no retraining, to a denser and mismatched single actuator."""
from wc_stream import POLICIES,TESTS,ROOTS,STEP,measured,tag
from mx_wcsum import SOURCES,grouping,N
from mx_flow import Task,DIR,dep,result
from qx_stats import export
from pathlib import Path
import json,numpy as np,os,sys
F=SOURCES+("wc_stream.py","mx_wcsum.py",DIR/"wcsum/summary/done.json")
def code(r,j):return "r"+str(r)+"_"+tag(j)
def nodes():return [(r,j)for r in ROOTS for j in range(0,N,STEP)]
def run(r,j,out):
    d,gap=measured(r,j)
    np.savez(out/"acted.npz",**d)
    result(dict(n=STEP,root=r,first=j,gap=gap,clock=len(d["time_ms"]),simulations=int(np.prod(d["y"].shape[:-1])),
                checks=STEP*len(POLICIES)*2))
def close(out):
    v=[];statuses=[]
    for r,j in nodes():
        p=dep(code(r,j));v.append(dict(np.load(p/"acted.npz")))
        s=json.loads((p/"result.json").read_text())
        assert (s["root"],s["first"])==(r,j)
        statuses.append(s)
    y,choices,clock=[np.concatenate([z[k]for z in v])for k in ("y","which","time_ms")]
    assert y.shape==(2*N,5,len(TESTS),3)and len(clock)==2*N*4
    assert np.isfinite(y).all()and np.isfinite(clock).all()
    delta=y[:,:1]-y
    strict=delta.min(-1)>=-1.e-7
    effort=delta[...,1:].min(-1)>=-1.e-7
    track=delta[...,0]>1.e-7
    risk=(y[...,1:]>1.05*y[:,:1,:,1:]+1.e-7).any(-1)
    rows=[];results=[];pairs=[]
    names=tuple(dict.fromkeys(q[0]for q in TESTS))
    rng=np.random.default_rng(62825)
    items=[];info=[]
    for k in names:
        group=np.array([i for i,q in enumerate(TESTS)if q[0]==k])
        ave=lambda v:v[:,group].mean(1)
        for g,I in grouping():
            for j,key in enumerate(POLICIES):
                x=y[I,j][:,group];d=delta[I,j][:,group];ok=strict[I,j][:,group]
                benefit=track[I,j][:,group];high=risk[I,j][:,group]
                safe=effort[I,j][:,group];same=choices[I,j][:,group]
                rows.append(dict(group=g,condition=k,policy=key,n=len(x),arms=x.shape[1],
                     loss_mrad=x[...,0].mean(),rms_nm=x[...,1].mean(),peak_nm=x[...,2].mean(),
                     track_mrad=d[...,0].mean(),rms_gain=d[...,1].mean(),peak_gain=d[...,2].mean(),
                     joint=int((ok&benefit).all(1).sum()),violated=int((~ok).any(1).sum()),
                     burden=int((~safe).any(1).sum()),over5=int(high.any(1).sum()),
                     angular=int(benefit.all(1).sum()),worst_mrad=d[...,0].min()))
            a=ave(delta[:,2,:,0]);d=ave(delta[:,1,:,0]);gain=a-d
            extra=(a-ave(delta[:,4,:,0]))-(d-ave(delta[:,3,:,0]))
            paid=ave(y[:,4,:,0]-y[:,3,:,0])
            assert abs(extra-paid-gain).max()<1.e-9
            records=dict(net_mrad=gain,extra_mrad=extra,paid_mrad=paid,
                       total_mrad=a,burden_rate=(~effort[:,2][:,group]).any(1).astype(float),
                       change=(choices[:,2][:,group]!=choices[:,4][:,group]).mean(1))
            results.append(dict(group=g,condition=k,n=len(gain[I]),**{s:z[I].mean()for s,z in records.items()},
                   better=int((gain[I]>1.e-7).sum()),worse=int((gain[I]<-1.e-7).sum()),
                   low=gain[I].min(),high=gain[I].max()))
            if g=="all":
                for key,u in records.items():
                    info.append(dict(condition=k,metric=key,n=len(u),value=u.mean()));items.append(u)
    mat=np.stack(items,1)/(2*N)
    yboot=[]
    for j in range(32):
        w=np.hstack([rng.multinomial(N,np.full(N,1./N),size=500)for r in ROOTS])
        yboot.append(w@mat)
    for item,(lo,hi)in zip(info,np.quantile(np.vstack(yboot),[.025,.975],axis=0).T):
        pairs.append(dict(**item,low=lo,high=hi))
    for a,b in ((rows,"outcomes"),(results,"paired"),(pairs,"intervals")):export(out/(b+".csv"),a)
    result(dict(n=len(y),cases=len(TESTS),initializations=1,simulations=sum(s["simulations"]for s in statuses),
          gold_checks=sum(s["checks"]for s in statuses),gap=max(s["gap"]for s in statuses),clock=len(clock),
          p50_ms=np.median(clock),p95_ms=np.quantile(clock,.95),max_ms=clock.max(),misses=int((clock>20.).sum())))
def plan():
    q={code(r,j):Task("mx_wcstream.py",(r,j),files=F)for r,j in nodes()}
    q["summary"]=Task("mx_wcstream.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
