"""Independent execution after all continuous braking commands have been signed."""
from mx_tnplan import (POP,ROOTS,SPEC,F0,DIR,Task,verify,dep,result,tag,Path,json,os,sys,np,export,plant,METHODS)
from tn_arm import replay
from tm_program import masks
from tc_score import paired,holm
from scipy.stats import binomtest
CHECK=(("neural","classic"),("mixed","classic_pair"),("neural_init","classic"),("neural","neural_init"),
       ("neural","direct"),("neural","nominal"),("classic","nominal"),("cautious","classic_pair"),("short","mixed"))
def run(r,i):
    with np.load(verify(DIR/"tnplan"/tag(r,i))/"plans.npz")as f:p=dict(f)
    a=[];calls=0;gap=0.
    for j,(h,rep,den)in enumerate(SPEC):
        y,n,g=replay(r,i,h,den,{k:v[j]for k,v in p.items()},rep=rep)
        a.append(y);calls+=n;gap=max(gap,g)
    plant.robot.cache_clear()
    return np.stack(a),dict(root=r,parent=i,calls=calls,gap=gap)
def plan():
    f=F0+("mx_tnexec.py","mx_tnplan.py","tc_score.py",DIR/"tnplan/summary/done.json")
    d={tag(r,i):Task("mx_tnexec.py",(r,i),files=f+(DIR/"tnplan"/tag(r,i)/"done.json",))for r,i in POP}
    d["summary"]=Task("mx_tnexec.py",("summary",),tuple(d))
    return d
def grade(out):
    checks=[];a=[]
    for r,i in POP:
        p=dep(tag(r,i))
        with np.load(p/"actual.npz")as f:a.append(f["y"])
        checks.append(json.loads((p/"result.json").read_text()))
    y=np.stack(a)
    assert y.shape==(len(POP),8,len(METHODS),56)
    s=statistics(y,METHODS,POP,CHECK)
    for k,v in s.items():export(out/(k+".csv"),v)
    export(out/"checks.csv",checks)
    result(dict(n=len(POP),logical=int(np.prod(y.shape[:-1])),calls=sum(v["calls"]for v in checks),
         max_prefix=max(t["gap"]for t in checks)))
def statistics(y,methods,pop,tests,nmain=2):
    roots,i=np.array(pop).T
    z=y[:,:,:1];delta=z-y;m=masks(y,z)
    gain=delta[...,1];ratio=-delta[...,6:30]/np.maximum(1.e-12,z[...,6:30])
    ok=m["full"];high=m["high"]
    v={k:(q.any(1) if k in ("high","rejected")else q.all(1))for k,q in m.items()}
    v.update(above50um=(ok&(gain>.05)).all(1),above100um=(ok&(gain>.1)).all(1))
    metric=dict(window_mm=gain.mean(1),whole_mm=delta[...,0].mean(1),terminal_mm=delta[...,4].mean(1),
       worst_pct=100.*ratio.max((1,3)),min_gain_mm=gain.min(1),rms_current_mA=-1.e3*delta[...,6:12].min((1,3)),
       rms_torque_mNm=-1.e3*delta[...,12:18].min((1,3)))
    parents=[];rows=[];pairs=[];primary=[];opportunity=[];reasons=[]
    for j,k in enumerate(methods):
        for h,(r,u)in enumerate(pop):
            parents.append(dict(root=r,parent=u,method=k,**{n:int(q[h,j])for n,q in v.items()},
                 **{n:q[h,j]for n,q in metric.items()},cells=int(ok[h,:,j].sum())))
    groups=[("all",i>=0),("play",i%2==0),("reversal",i%2==1),*((str(t),roots==t)for t in np.unique(roots))]
    for g,mask in groups:
        I=np.flatnonzero(mask)
        if not len(I):continue
        for j,k in enumerate(methods):
            rows.append(dict(group=g,method=k,n=len(I),**{n:int(q[I,j].sum())for n,q in v.items()},
              **{n:(q[I,j].mean()if n in ("window_mm","whole_mm","terminal_mm")else q[I,j].min()if n=="min_gain_mm"else q[I,j].max())for n,q in metric.items()},
              cells=int(ok[I,:,j].sum()),paths=len(I)*y.shape[1],absolute_mm=float(y[I,:,j,1].mean())))
            if g=="all":
                increased=(-delta[I,:,j]>1.e-7)
                counts=increased.any(1).sum(0)
                for row in range(2,54):reasons.append(dict(method=k,column=row,increased=int(counts[row]),
                     sole=int((m["strict"][I,:,j].all(1)&(increased[:,:,2:30].any(1).sum(-1)==1)&increased[:,:,row].any(1)).sum())if row<30 else ""))
        for field in ("strict","task","full","window"):
            hits=m[field][I]
            opportunity.append(dict(group=g,n=len(I),target=field,fixed=int(hits.all(1).any(1).sum()),
                any_per_cell=int(hits.any(-1).all(1).sum()),cells=int(hits.any(-1).sum())))
        for j,(left,right)in enumerate(tests):
            for f in ("full","task","high","window_mm"):
                z0=v[f]if f in v else metric[f]
                d=z0[:,methods.index(left)].astype(float)-z0[:,methods.index(right)]
                row=dict(group=g,left=left,right=right,metric=f,**paired(d,I,roots,f in v));pairs.append(row)
                if g=="all"and f=="full"and j<nmain:primary.append(row)
    if primary:holm(primary)
    return dict(scores=rows,parents=parents,pairs=pairs,opportunity=opportunity,blocks=reasons)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        a,v=run(*map(int,sys.argv[1:]))
        np.savez(out/"actual.npz",y=a);result(v)
