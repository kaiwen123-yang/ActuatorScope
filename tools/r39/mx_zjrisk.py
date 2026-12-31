"""Frozen B-guided reallocation on new parents. No tuning or target-axis selection on these outcomes."""
from zj_risk import *
from mx_zxtrial import tag,packseq,DIR,verify,Task,result,dep,export,tables,adjust,joint_contact
from pathlib import Path
import os,sys,json
ROOTS=(4190031,4190032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
SOURCES=NF+("mx_zjrisk.py",DIR/"zhtrial/summary/done.json",DIR/"zjpool/summary/done.json")
def decide(r,i,out):
    s=sw_sample(r,i);m,ws,n,prior,b,c=setup();models=load("paired");gate=gate_model()
    offers=packseq([generate_all(s,m,w[0],r,i,n,prior,b,c,models,gate)for w in ws])
    np.savez(out/"policy.npz",**offers)
    result(dict(r=r,i=i,keys=OPTIONS))
def score(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    d=np.load(dep(tag(r,i))/"policy.npz");v=[];calls=0
    for j,w in enumerate(ws):
        block=[]
        for rep in (0,1):
            for sub in (2,4):
                data=[];memo={};start={}
                for a,(t,z)in enumerate(zip(d["tap"][j],d["z"][j])):
                    key=int(t),z.tobytes()
                    if key not in memo:
                        q=episode(s,m,w[0],r,i,int(t),wrap(z),rep=rep,sub=sub);calls+=1
                        if sub==2:np.testing.assert_array_equal(q["cmd"][:25],d["prior"if t else "origin"][j])
                        if a!=1:
                            if t in start:np.testing.assert_array_equal(start[t],q["cmd"][:30])
                            else:start[t]=q["cmd"][:30]
                        memo[key]=q["y"]
                    data.append(memo[key])
                block.append(data)
        v.append(block)
    assert np.isfinite(v).all()
    np.savez(out/"score.npz",y=v)
    result(dict(r=r,i=i,calls=calls))
def report(out):
    y=[];stat=[];calls=0
    for r,i in GRID:
        t=tag(r,i);p=dep("v"+t)
        y.append(np.load(p/"score.npz")["y"]);stat.append(dict(np.load(dep(t)/"policy.npz")))
        calls+=json.loads((p/"result.json").read_text())["calls"]
    d=packseq(stat);y=np.stack(y);b=y[:,:,:,:1];st=joint_contact(y,b)
    pairs=[(t,"fraction")for t in ("certified","auto","first","fifth","margin","best","paired","short")]
    pairs.extend([("certified","source"),("auto","margin"),("best","paired")])
    s=tables(out,"risk",y,OPTIONS,pairs,{"all":list(range(1,len(OPTIONS)))})
    adjust(out,"k3")
    j=OPTIONS.index("fraction")
    rise=(y[:,:,:,j,16:]-y[:,:,:,0,16:])>1.e-7
    actual=rise.any(2)
    a=actual[:,:,:12]|actual[:,:,12:]
    rx=d["energy"].argsort(-1)[:,:,::-1]
    idx=np.arange(len(y))%4
    rows=[]
    moving=(abs(d["z"][:,:,j]).max((2,3))>1.e-10)
    for group,ix in (("all",np.ones(len(y),dtype=bool)),("known",idx<2),("new",idx>=2)):
        mask=moving&ix[:,None]
        for name,q in (("any",mask&a.any(-1)),("one",mask&(a.sum(-1)==1)),
            ("after_task",mask&a.any(-1)&st["task"][:,:,:,j].all(2))):
            lab=a[q];order=rx[q]
            take=lambda k:np.take_along_axis(lab,k,1).any(1)
            hits=take(order[:,:1])
            rows.append(dict(group=group,panel=name,histories=int(q.sum()),parents=int(q.any(1).sum()),
                top1=int(hits.sum()),top3=int(take(order[:,:3]).sum()),first=int(lab[:,[0,6]].any(1).sum()),
                first_current=int(lab[:,0].sum()),fifth=int(lab[:,4].sum()),
                margin=int(take(d["weakest"][q][:,None]).sum()),expected=float(lab.sum()/12.)))
    export(out/"predicted.csv",rows)
    activity=[]
    for k,key in enumerate(OPTIONS):
        change=abs(d["z"][:,:,k]-d["z"][:,:,j]).max((2,3))>1.e-10
        delta=y[:,:,:,k,16:]-b[:,:,:,0,16:]
        status=(delta>1.e-7).any(2)
        target=d["axis"][:,:,None]
        fixed=np.take_along_axis(a,target,2)[...,0]
        residual=np.take_along_axis(status[:,:,:12]|status[:,:,12:],target,2)[...,0]
        activity.append(dict(method=key,parents=len(y),histories=3*len(y),
            changed=int(change.sum()),any_parent=int(change.any(1).sum()),
            target_recovered=int((fixed&~residual&change).sum()),new_burden=int(((status&~actual).any(-1)&change).sum()),
            recovered=int((s["joint"][:,k]&~s["joint"][:,j]).sum()),lost=int((~s["joint"][:,k]&s["joint"][:,j]).sum())))
    export(out/"activity.csv",activity)
    result(dict(roots=ROOTS,n=144,calls=calls,logical=144*12*len(OPTIONS),taps=int((d["tap"][:,:,j]>0).sum()),
       max_score_gap=d["gap"].max(),accepted=int(d["veto_pass"].sum()),
       chosen_rms=np.bincount(d["axis"].ravel(),minlength=12).tolist()))
def plan():
    jobs={}
    for r,i in GRID:
        k=tag(r,i)
        jobs[k]=Task("mx_zjrisk.py",("plan",r,i),files=SOURCES)
        jobs["v"+k]=Task("mx_zjrisk.py",("score",r,i),(k,))
    jobs["summary"]=Task("mx_zjrisk.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="report":report(out)
    else:dict(plan=decide,score=score)[op](int(sys.argv[2]),int(sys.argv[3]),out)
