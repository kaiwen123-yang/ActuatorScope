"""Canonical columns for six-axis braking. Preserve all signed decisions and binary scores."""
from pathlib import Path
import csv
import numpy as np
from mx_flow import DIR,verify
from qx_stats import export
def correct(y,methods,pop,table):
    """Use numeric labels in tm_program.score. Do not rely on the order in tn_solver.positions."""
    assert y.shape==(len(pop),8,len(methods),56)and len(set(pop))==len(pop)
    assert methods[0]=="hold"and np.isfinite(y).all()
    r,i=np.array(pop).T
    names={"all":i>=0,"play":i%2==0,"reversal":i%2==1,**{str(k):r==k for k in np.unique(r)}}
    d=y[:,:,:1,4:6]-y[...,4:6]
    ix={p:l for l,p in enumerate(pop)}
    for section in ("scores","parents"):
        rows=table[section]
        n=len(pop) if section=="parents"else len(names)
        assert len(rows)==n*len(methods)
        out=[];seen=set()
        for v in rows:
            key=(int(v["root"]),int(v["parent"]))if section=="parents"else v["group"]
            m=methods.index(v["method"])
            assert (key,m)not in seen
            seen.add((key,m))
            mask=ix[key]if section=="parents"else names[key]
            q=d[mask,:,m,:].reshape(-1,2)
            assert abs(float(v["terminal_mm"])-q[:,0].mean())<1.e-11 and "overrun_mm"not in v
            # Recompute the complete outcome directly. Both 4 and 5 have always been in the inequality.
            a=y[mask,:,m,:].reshape(-1,8,56);ref=y[mask,:,0,:].reshape(-1,8,56)
            assert a.shape==ref.shape and len(q)==8*len(a)
            delta=a-ref
            strict=(delta[...,:2]<-1.e-7).all((1,2))
            task=strict&(delta[...,2:6]<=1.e-7).all((1,2))
            full=task&(delta[...,6:30]<=1.e-7).all((1,2))&(a[...,54:56]==0.).all((1,2))
            assert int(v["full"])==full.sum() and int(v["strict"])==strict.sum() and int(v["task"])==task.sum()
            x={}
            for k,z in v.items():
                if k=="terminal_mm":
                    x["overrun_mm"]=z
                    x[k]=q[:,1].mean()
                else:x[k]=z
            out.append(x)
        table[section]=out
    return table
def rebuild(stage,out):
    assert stage in ("tn","tq","tt")
    p=verify(DIR/(stage+"exec")/"summary")
    table={}
    for k in ("parents","scores"):
        with (p/(k+".csv")).open(newline="")as f:table[k]=list(csv.DictReader(f))
    methods=tuple(v["method"]for v in table["scores"]if v["group"]=="all")
    pop=[(int(v["root"]),int(v["parent"]))for v in table["parents"]if v["method"]=="hold"]
    data=[]
    for r,i in pop:
        f=verify(DIR/(stage+"exec")/("p%d_%d"%(r,i)))
        with np.load(f/"actual.npz")as z:data.append(z["y"])
    y=np.stack(data)
    items=correct(y,methods,pop,table)
    for k,v in items.items():export(out/(stage+"_"+k+".csv"),v)
    return dict(stage=stage,parents=len(pop),policies=len(methods),checked=int(np.prod(y.shape[:3])),
                table_rows=sum(map(len,items.values())))
def statistics(y,methods,pop,tests,nmain=2):
    from mx_tnexec import statistics as legacy
    return correct(y,methods,pop,legacy(y,methods,pop,tests,nmain))
def check_indices():
    from tm_program import score
    from types import SimpleNamespace
    from tl_plant import plant
    # Known peak before the last stop, different final Euclidean error.
    tr=SimpleNamespace(start=500,stop=2400,task="brake",case=350,target=np.zeros((2400,4)))
    tr.target[850:1400,0]=.06
    a=np.zeros((2400,100))
    a[:,44:47]=tr.target[:,:3]
    a[932,44]+=.003
    a[-1,45]=.002
    b=score(tr,a,np.zeros(48))
    np.testing.assert_allclose(b[4:6],[3.,2.],atol=1.e-12,rtol=0.)
    plant.robot.cache_clear()
    return b[4:6].tolist()
if __name__=="__main__":print(check_indices())
