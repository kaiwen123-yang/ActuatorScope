"""ZL discovery only: no reuse as unseen results."""
from zl_path import *
from mx_flow import Task,verify,dep,result
from dx_contactctl import joint_contact
from qx_stats import export
import json,sys,os
from pathlib import Path
GRID=tuple((r,i)for r in (4080031,4080032)for i in range(72))
def tag(r,i):return f"p{r}_{i}"
def lock(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh()[0][0];a,d=prep(s,m,w,r,i)
    z,scores,t=plans(a,d,ensemble("joint"),[models(k)for k in ("tangent","nodual")],True)
    assert np.isfinite(z).all()
    np.savez(out/"sealed.npz",move=z,diagnostic=scores,tests=t)
    result(dict(root=r,i=i,n=len(z)))
def run(r,i,out):
    x=np.load(dep(tag(r,i))/"sealed.npz")["move"];s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh()[0][0]
    ys=[];calls=0
    for j in (0,1):
        q=[];table={}
        for z in x:
            k=z.tobytes()
            if k not in table:table[k]=episode(s,m,w,r,i,z=wrap(z),rep=j)["y"];calls+=1
            q.append(table[k])
        ys.append(q)
    y=np.array(ys)
    with np.load(verify(DIR/"zkcontrol"/("run"+tag(r,i)))/"y.npz")as f:
        ref=f["y"][0,::2]
        np.testing.assert_array_equal(y[:,0],ref[:,0])
        np.testing.assert_allclose(y[:,1],ref[:,4],rtol=0.,atol=1.e-8)
    np.savez(out/"actual.npz",y=y);result(dict(root=r,i=i,calls=calls))
def grade(out):
    z=[];tests=[];y=[];n=0
    for r,i in GRID:
        a=tag(r,i);b="act"+a
        with np.load(dep(a)/"sealed.npz")as f:
            z.append(f["diagnostic"]);tests.append(f["tests"])
        y.append(np.load(dep(b)/"actual.npz")["y"]);n+=json.loads((dep(b)/"result.json").read_text())["calls"]
    z=np.stack(z);y=np.stack(y);f=joint_contact(y,y[:,:,:1])
    gain=y[:,:,:1,1]-y[...,1]
    tables=[];item=[]
    for k,name in enumerate(SCHEMES):
        ok=f["joint"][:,:,k].all(1)
        tables.append(dict(method=name,n=len(y),changed=int((z[:,k,1]>0.).sum()),
           task=int(f["task"][:,:,k].all(1).sum()),joint=int(ok.sum()),
           large=int((ok&(gain[:,:,k]>.01).all(1)).sum()),over5=int(f["over5"][:,:,k].any(1).sum()),
           predicted=z[:,k,0].mean(),realized=gain[:,:,k].mean()))
        for t in np.flatnonzero(ok):
            item.append(dict(root=GRID[t][0],parent=GRID[t][1],method=name,min_N=gain[t,:,k].min()))
    export(out/"screen.csv",tables);export(out/"witness.csv",item)
    result(dict(n=len(y),calls=n,checks=["readout","all","task","rms","peak"],
        quantiles=np.quantile(tests,[.5,.95,1.],axis=0).tolist(),over=(np.stack(tests)>.01).sum(0).tolist(),
        opportunity=int(f["joint"].all(1).any(1).sum()),big=int((f["joint"]&(gain>.01)).all(1).any(1).sum())))
def plan():
    tasks={}
    for r,i in GRID:
        k=tag(r,i)
        tasks[k]=Task("mx_zlpilot.py",("lock",r,i),files=PATH_FILES+("qx_stats.py",))
        tasks["act"+k]=Task("mx_zlpilot.py",("run",r,i),(k,),files=(DIR/"zkcontrol"/("run"+k)/"done.json",))
    tasks["summary"]=Task("mx_zlpilot.py",("grade",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);t=sys.argv[1]
    if t=="grade":grade(out)
    else:dict(lock=lock,run=run)[t](int(sys.argv[2]),int(sys.argv[3]),out)
