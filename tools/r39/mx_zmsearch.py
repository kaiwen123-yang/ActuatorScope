"""One-history development search with paired futures on 4090031/32. Not independent validation."""
from zm_ensemble import *
from pathlib import Path
from mx_flow import Task,dep,result
from mx_zltrial import GRID,tag
from dx_contactctl import joint_contact
from qx_stats import export
import os,sys,json
def proposal(r,i,out):
    m,ws,n,readers=read();sample=sw_sample(r,i);a,d=prep(sample,m,ws[0][0],r,i)
    v,diag=generate(a,d,n,readers)
    z=np.load(verify(DIR/"zltrial"/tag(r,i))/"sealed.npz")["move"][0,4]
    err=float(abs(v[1]-z).max())
    assert err<1.e-9,err
    np.savez(out/"proposal.npz",u=v,info=diag);result(dict(root=r,idx=i,err=err))
def play(r,i,out):
    v=np.load(dep(tag(r,i))/"proposal.npz")["u"]
    m=load_control(["fuse"]);w=weigh()[0][0];s=sw_sample(r,i)
    rows=[];calls=0
    for rep in range(2):
        data=[];memo={}
        for z in v:
            k=z.tobytes()
            if k not in memo:
                memo[k]=episode(s,m,w,r,i,z=wrap(z),rep=rep)["y"]
                calls+=1
            data.append(memo[k])
        rows.append(data)
    y=np.stack(rows)
    with np.load(verify(DIR/"zltrial"/("act"+tag(r,i)))/"actual.npz")as f:
        np.testing.assert_allclose(f["y"][0,::2,4,:],y[:,1],rtol=0.,atol=1.e-8)
    np.savez(out/"actual.npz",y=y);result(dict(calls=calls))
def close(out):
    keys=[tag(*x)for x in GRID]
    y=np.stack([np.load(dep("a"+k)/"actual.npz")["y"]for k in keys])
    v=np.stack([np.load(dep(k)/"proposal.npz")["info"]for k in keys])
    f=joint_contact(y,y[:,:,:1]);d=y-y[:,:,:1];full=f["joint"].all(1);rows=[]
    for j,k in enumerate(("hold",*RULES)):
        gain=-d[:,:,j,1];both=full[:,j]
        rows.append(dict(method=k,n=len(y),nonzero=int((v[:,j,0]>0.).sum()),force=int(f["force"][:,:,j].all(1).sum()),
            task=int(f["task"][:,:,j].all(1).sum()),joint=int(both.sum()),large=int((both&(gain>.01).all(1)).sum()),
            over5=int(f["over5"][:,:,j].any(1).sum()),proposed_N=v[:,j,0].mean(),actual_N=gain.mean(),
            gained=int((both&~full[:,1]).sum()),lost=int((full[:,1]&~both).sum())))
    export(out/"screen.csv",rows)
    result(dict(n=len(y),calls=sum(json.loads((dep("a"+k)/"result.json").read_text())["calls"]for k in keys),
            full=int(full.any(1).sum()),large=int((full&(-d[...,1]>.01).all(1)).any(1).sum())))
def plan():
    jobs={}
    for r,i in GRID:
        t=tag(r,i)
        jobs[t]=Task("mx_zmsearch.py",("pre",r,i),files=PFILES+("qx_stats.py",DIR/"zltrial"/t/"done.json"))
        jobs["a"+t]=Task("mx_zmsearch.py",("play",r,i),(t,),files=(DIR/"zltrial"/("act"+t)/"done.json",))
    jobs["summary"]=Task("mx_zmsearch.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="close":close(out)
    else:dict(pre=proposal,play=play)[op](int(sys.argv[2]),int(sys.argv[3]),out)
