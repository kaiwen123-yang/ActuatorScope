"""Frozen controller directions on the last 24 systems of the 96-parent fitting pilot.
Privileged local slopes are read only after regular actions are signed. No deployment claim."""
from zu_search import *
from zs_basis import person,prep_code,keys,GROUP,IDX
from zs_read import dataset,files
from zt_input import inputs_for
from mx_ztfit import VARIANTS
from mx_flow import Task,result,verify,DIR,dep
from qx_stats import export
from dx_contactctl import joint_contact
from zp_move import packseq
from pathlib import Path
import os,sys,json
JOBS=range(72,96)
NAMES=tuple(options())
ALT=("truth_ray_screen","truth_1","truth_.36","truth_.10","truth_.03","truth_.01")
def case(j):return "p"+str(j)
def settings(j):
    r=GROUP["fit"][0];i=person("fit",j);tap=prep_code("fit",j)
    return r,i,tap,sw_sample(r,i),load_control(["fuse"]),weigh()[0][0]
def get(k,j):
    with np.load(verify(DIR/"ztpilot"/k)/"pred.npz")as f:
        return [{u:f[u][j-72,v]for u in ("G","prob")}for v in range(2)]
def sealed(j,out):
    r,i,tap,s,m,w=settings(j)
    pk=np.load(verify(DIR/"ztpeaks"/("fit"+str(j//12*12)))/"peaks.npz")["jac"][j%12]
    inputs=verify(DIR/"zsdata"/("pfit"+str(j//2*2)))
    q=np.load(inputs/"legal.npz")["response"][j%2]
    nets=ensemble("joint");reader=models("tangent");pred={k:get(k,j)for k in VARIANTS}
    changes=[]
    for v,t in enumerate(keys(i)):
        a,d=collect(s,m,w,r,t,tap)
        ctx=problem(a,d,nets,reader);x=ctx[-1]
        np.testing.assert_allclose(x["response"],q[v],rtol=1.e-9,atol=1.e-9)
        x["pkgrad"]=pk[v]
        rows=[solve(ctx,pred[k][v],**kw)for k,kw in options().values()]
        changes.append(dict(**packseq(rows),cmd=d["cmd"]))
    data=packseq(changes)
    assert np.isfinite(data["z"]).all()
    np.savez(out/"lock.npz",**data)
    result(dict(j=j,modes=NAMES,tap=tap))
def evaluate(j,out):
    from zs_basis import EPS
    r,i,tap,s,m,w=settings(j);d=dict(np.load(dep(case(j))/"lock.npz"))
    labels=verify(DIR/"zsdata"/("fit"+str(j//2*2)))
    V=np.load(labels/"teacher.npz")["y"][j%2]
    y=V[...,IDX];g=(y[...,1:61,:]-y[...,61:,:]).swapaxes(-1,-2)/(2.*EPS)
    nets=ensemble("joint");reader=models("tangent")
    calls=0;arms=[];directional=[];upper=[]
    for v,t in enumerate(keys(i)):
        a,q=collect(s,m,w,r,t,tap);ctx=problem(a,q,nets,reader)
        R=ctx[-1];hero=dict(R,response=g[v])
        # This diagnostic alone sees the measured gradient of two futures.
        u,c,h,marg=program(hero,a.geom,g[v].mean(0),kind="equal",mode="physical")
        screened,_,alpha,_=eval_step(ctx[1],ctx[3],ctx[0][2],u)
        union=[*d["z"][v],screened,*[u*scale for scale in (1.,.36,.10,.03,.01)]]
        partial=np.vstack([d["ray"][v],c])
        directional.append(np.einsum("fij,mj->fmi",g[v],partial))
        upper.append(float(abs(u).max()))
        ys=[]
        for rep in (0,1):
            held=V[v,rep,0]
            memo={np.zeros((39,6)).tobytes():held};row=[]
            for z in union:
                digest=z.tobytes()
                if digest not in memo:
                    val=episode(s,m,w,r,t,tap,wrap(z),rep=rep)
                    np.testing.assert_array_equal(val["cmd"][:25],d["cmd"][v])
                    memo[digest]=val["y"];calls+=1
                row.append(memo[digest])
            ys.append([held,*row])
        arms.append(ys)
    assert np.isfinite(arms).all()
    np.savez(out/"evaluation.npz",y=arms,d=directional,teacher=upper)
    result(dict(j=j,calls=calls))
def report(out):
    data=[];slope=[];count=[];tape=[];called=0
    for j in JOBS:
        p=dep("test"+str(j));f=np.load(p/"evaluation.npz")
        data.append(f["y"]);slope.append(f["d"]);called+=json.loads((p/"result.json").read_text())["calls"]
        h=np.load(dep(case(j))/"lock.npz")
        count.append(h["nonzero"]);tape.append(abs(h["z"]).max((-1,-2)))
    y=np.stack(data);raw=np.stack(slope);steps=np.stack(tape)
    assert y.shape==(24,2,2,1+len(NAMES)+len(ALT),40)
    a=y[:,:,:,1:];b=y[:,:,:,:1];k=joint_contact(a,b)
    gain=b[...,1]-a[...,1];records=[]
    for j,tag in enumerate(NAMES+ALT):
        both=lambda v:v[...,j].all(2)
        H=both(k["joint"]);l=both(k["joint"]&(gain>.01))
        slope=""
        if j<=len(NAMES)and j>0:
            t=raw[...,j,:];slope=int(((t[...,:2]<-DRY).all(-1)&(t[...,2:]<=DRY).all(-1)).all(2).sum())
        records.append(dict(method=tag,parents=24,arm_trials=48,
          rays=int(np.stack(count)[:,:,j].sum())if j<len(NAMES)else "",
          edited=int((steps[:,:,j]>0).sum())if j<len(NAMES)else "",
          linear=slope,task=int(both(k["task"]).sum()),joint=int(H.sum()),pair_pass=int(H.all(1).sum()),
          large=int(l.sum()),over5=int(k["over5"][...,j].any(2).sum()),gain_N=gain[...,j].mean()))
    export(out/"control.csv",records)
    group=k["joint"].all(2);s=len(NAMES)
    result(dict(n=24,conditions=48,calls=called,candidate_union=int(group[:,:,:s].any(2).sum()),
            privileged_ray_union=int(group[:,:,s:].any(2).sum())))
def plan():
    f=UF+("mx_ztpilot.py",)+tuple(DIR/"ztpilot"/k/"done.json"for k in VARIANTS)+inputs_for("fit",96)
    jobs={}
    for j in JOBS:
        jobs[case(j)]=Task("mx_zupilot.py",("lock",j),files=f)
        jobs["test"+str(j)]=Task("mx_zupilot.py",("execute",j),(case(j),))
    jobs["summary"]=Task("mx_zupilot.py",("grade",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="grade":report(out)
    else:dict(lock=sealed,execute=evaluate)[sys.argv[1]](int(sys.argv[2]),out)
