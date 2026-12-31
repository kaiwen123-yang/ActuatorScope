"""New parents; continuous geometry and control choices locked before closed-loop assessment."""
from zk_solve import (nominal,old,designs,derive,direction,screen,support,spline,simulated,sw_sample,
    plant,load_control,weigh,ensemble,SOLVE,joint_contact,flags,sim,DRY)
from mx_flow import Task,result,DIR,verify,dep
from qx_stats import export
from mx_qxscore import tables
from pathlib import Path
import os,sys,json,numpy as np
ROOTS=(4080031,4080032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
ARMS=("hold","nr","prior","shift","correct","broad","band")
PICK=("optimistic","insured")
def tag(r,i):return f"p{r}_{i}"
def branch(s,m,w,r,i,nets):
    a,d,pkt=nominal(s,m,w,r,i)
    nr,ng=old(a,pkt,m)
    past=support(a,d);B=spline()
    b=[derive(v,B)for v in designs(a,d,m,nets)[:7]]
    z=[np.zeros_like(nr),nr];g=[0.,ng]
    for ix,kw in (([0],{}),([1],{}),([2],{}),([1],dict(axis=.45,width=5.)),([1,3,4,5,6],{})):
        ctx=[b[j]for j in ix]
        u=direction(ctx,past,a.geom,a.ref["qr"][25:],**kw)
        v,gain,_,_=screen(ctx,u,past);z.append(v);g.append(gain)
    # Independent of scoring. Require improvement in both replays and preserve every old inequality.
    q=np.array([[flags(sim(b[j]["v"],v)["y"],b[j]["y"],past)for v in z]for j in (1,2)])
    ready=(q[:,:,:2].max(axis=(0,2))<-DRY)&(q[:,:,2:].max(axis=(0,2))<=DRY)
    ok=int(np.where(ready,-q[:,:,1].max(0),0.).argmax())
    return dict(move=np.stack(z),gain=np.array(g),pick=np.array([np.argmax(g),ok]),preview=q,
            commanded=d["cmd"],state=d["anchor"])
def prepare(r,i,out):
    m=load_control(["fuse"]);w=weigh();s=sw_sample(r,i);nets=ensemble("joint")
    d=[branch(s,m,a[0],r,i,nets)for a in w]
    for k in d[0]:assert np.isfinite([v[k]for v in d]).all()
    np.savez(out/"plans.npz",**{k:np.stack([v[k]for v in d])for k in d[0]})
    result(dict(root=r,parent=i,arms=ARMS,choices=PICK))
def execute(r,i,out):
    with np.load(dep(tag(r,i))/"plans.npz")as f:mv=f["move"];cmd=f["commanded"]
    from zk_io import episode
    from zk_solve import wrap
    m=load_control(["fuse"]);s=sw_sample(r,i);ws=weigh()
    y=[];count=0
    for j,w in enumerate(ws):
        cells=[]
        for rep in (0,1):
            for sub in (2,4):
                row=[];cache={}
                for v in mv[j]:
                    k=v.tobytes()
                    if k not in cache:
                        q=episode(s,m,w[0],r,i,z=wrap(v),rep=rep,sub=sub);count+=1
                        if sub==2:np.testing.assert_array_equal(q["cmd"][:25],cmd[j])
                        if not cache:past=q["cmd"][:25]
                        np.testing.assert_array_equal(q["cmd"][:25],past)
                        cache[k]=q["y"]
                    row.append(cache[k])
                cells.append(row)
        y.append(cells)
    assert np.isfinite(y).all()
    np.savez(out/"y.npz",y=y)
    result(dict(root=r,i=i,calls=count,logical=len(ARMS)*12))
def adjust(out,suffix):
    for p in out.glob("*.csv"):
        s=p.read_text()
        for a,b in (("r31",suffix+"1"),("r32",suffix+"2")):
            s=s.replace(a+",",b+",")
        p.write_text(s)
def close(out):
    y=[];act=[];effects=[];calls=0
    for r,i in GRID:
        a=dep(tag(r,i));b=dep("run"+tag(r,i))
        with np.load(a/"plans.npz")as f:q=f["pick"];g=f["gain"];pr=f["preview"]
        row=np.load(b/"y.npz")["y"]
        take=np.take_along_axis(row,q[:,None,:,None],2);y.append(np.concatenate((row,take),axis=2))
        calls+=json.loads((b/"result.json").read_text())["calls"]
        effects.append(g);act.append(q)
    y=np.stack(y);arms=(*ARMS,*PICK)
    g=np.stack(effects)
    pairs=[("correct",t)for t in ("nr","shift","prior","band","broad")]+[
            ("insured","optimistic"),("insured","nr"),("band","prior")]
    z=tables(out,"z",y,arms,pairs,{"all":list(range(1,len(ARMS))),"new":list(range(2,len(ARMS))),"main":[4,5]})
    gain=y[:,:,:,:1,1]-y[...,1]
    table=[]
    for j,k in enumerate(arms):
        for t in np.flatnonzero(z["joint"][:,j]):
            table.append(dict(root=GRID[t][0],parent=GRID[t][1],method=k,minimum_N=gain[t,:,:,j].min(),
                              large=int(z["large"][t,j])))
    if table:export(out/"witness.csv",table)
    q=joint_contact(y,y[:,:,:,:1])
    stats=[]
    for j,k in enumerate(arms):
        stats.append(dict(method=k,n=len(y),first=int(q["joint"][:,0,0,j].sum()),
            first_four=int(q["joint"][:,0,:,j].all(1).sum()),any_of_12=int(q["joint"][:,:,:,j].any((1,2)).sum()),
            full=int(z["joint"][:,j].sum()),predicted=float(g[:,:,j].mean())if j<len(ARMS)else"",
            realized=float(gain[:,:,:,j].mean())))
    export(out/"repeat.csv",stats);adjust(out,"z3")
    result(dict(roots=ROOTS,n=len(y),logical=len(y)*len(ARMS)*12,calls=calls,successful=len(table),
          retained=np.sum(np.stack(act)==0,(0,1)).tolist()))
def plan():
    jobs={};src=SOLVE+("mx_qxscore.py","qx_stats.py")
    for r,i in GRID:
        k=tag(r,i)
        jobs[k]=Task("mx_zkcontrol.py",("prepare",r,i),files=src)
        jobs["run"+k]=Task("mx_zkcontrol.py",("execute",r,i),(k,))
    jobs["summary"]=Task("mx_zkcontrol.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="close":close(out)
    else:dict(prepare=prepare,execute=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
