"""New development test. Independently sign a state-dependent continuous solution for each observed history."""
from wa_train import load,predict,MODES
from wa_fields import encode
from wa_solver import action,retained,shuffle,length
from mx_wapredict import FILES
from zh_bank import (HB,system,setup,gate_model,load_control,weigh,sw_sample,episode,wrap)
from mx_zxtrial import (collect,precommit,request,nominal,old,tag,export,tables,adjust,joint_contact,packseq,plant)
from zx_joint import map_to_tape,proposal,checked
from zf_retract import verify_trials,feasible
from zu_search import solve
from zj_risk import smaller
from mx_flow import DIR,Task,result,verify,dep
import numpy as np,os,json,sys
from pathlib import Path
ROOTS=(4220031,4220032)
PEOPLE=tuple((r,i)for r in ROOTS for i in range(72))
EXTRA=(*MODES,"mean","shuffled","light","tight")
ALL=("hold","nr","wide","wide36","source","fraction","short",*EXTRA,"full","joint36","matched_old","matched_new")
TRAIN=FILES+HB+("zj_risk.py","wa_metrics.py","wa_solver.py","mx_wdtrial.py","dx_activeqp.cpp")
def inputs(x):
    return encode({k:z[None,None]for k,z in x.items()if k in
      ("aux","q","scale","response","ref","corrected","h","past","base","W","integrated")})
def matched(ctx,v,w):
    # Both use the same maximum commanded reference correction *after* line search.
    level=min(abs(v).max(),abs(w).max())
    if level<1.e-10:return v,v,False
    pair=np.stack([q*(level/abs(q).max())for q in (v,w)])
    if not feasible(verify_trials(ctx,pair).max(1)).all():return v,v,False
    return pair[0],pair[1],True
def prior(ctx,B,C):
    A,d=retained(ctx,B,C)
    a,meta=action(A,d,None,0.)
    v=map_to_tape(C["L"][:,12:]@a)
    base=proposal(ctx,B,C,"strict")
    gap=float(abs(base-v).max());assert gap<1.e-8
    return A,d,gap,checked(ctx,base,B)
def forecasts(x,fields):
    q=inputs(x)
    return q,{k:predict(q,m)[0,0]for k,m in fields.items()}
def step(ctx,b,c,A,d,Q,strength=24.):
    v,h=action(A,d,Q,strength)
    z=map_to_tape(c["L"][:,12:]@v)
    y=checked(ctx,z,b)
    return y,h
def plan_one(s,m,w,r,i,n,read,B,C,gate,fields):
    switch=precommit(s,m,w,r,i,gate)[0]
    tap=2*int(switch[-1])
    a,h,p=nominal(s,m,w,r,i)
    nr=old(a,p,m)[0]
    ctx,H,b,c,obs=system(s,m,w,r,i,tap,n,read,B,C)
    np.testing.assert_array_equal(switch,request(obs,gate)[0])
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    A,d,gap,base=prior(ctx,b,c)
    fraction=smaller(ctx,base,.65)
    x,bank=forecasts(ctx[-1],fields)
    L=x["L"][0,0];assert abs(L-c["L"][:,12:]).max()<1.e-10
    bank.update(mean=bank["joint"].mean(0,keepdims=True),shuffled=shuffle(bank["joint"]),
        light=bank["joint"],tight=bank["joint"])
    actions=[np.zeros_like(wide),nr,wide,smaller(ctx,wide,.36),base,fraction,smaller(ctx,base,.36)]
    details=[];full=None
    for label in EXTRA:
        z,proof=step(ctx,b,c,A,d,bank[label],{"light":6.,"tight":96.}.get(label,24.))
        if label=="joint":full=z
        actions.append(smaller(ctx,z,.65))
        details.append([proof["valid"],proof["rc"],proof.get("primal",0.),proof.get("tight",0.)])
    o,z,allow=matched(ctx,fraction,actions[ALL.index("joint")])
    actions.extend([full,smaller(ctx,full,.36),o,z])
    ready=np.stack(actions)
    # Only the historical NR method keeps its own earlier u25 authority.
    assert ready.shape==(len(ALL),39,6)and not ready[2:,:5].any()and not ready[0].any()
    assert np.array_equal(ready[1],nr)and abs(nr).max()<=.005001
    assert np.isfinite(ready).all()and abs(ready[2:]).max()<=.003751
    assert abs(abs(o).max()-abs(z).max())<1.e-10
    schedule=np.full(len(ALL),tap);schedule[:2]=0
    return dict(actions=ready,proof=details,tap=schedule,cmd=obs["cmd"],origin=h["cmd"],equivalent=allow,gap=gap)
def lock(r,i,out):
    m,weights,n,read,B,C=setup()
    gate=gate_model();models={k:load(k)for k in MODES}
    s=sw_sample(r,i)
    z=packseq([plan_one(s,m,w[0],r,i,n,read,B,C,gate,models)for w in weights])
    np.savez(out/"locked.npz",**z)
    result(dict(root=r,parent=i,policies=ALL,maxerr=float(z["gap"].max())))
def score(r,i,out):
    s=sw_sample(r,i);z=np.load(dep(tag(r,i))/"locked.npz")
    y=[];count=0;m=load_control(["fuse"]);weights=weigh()
    for h,w in enumerate(weights):
        hist=[]
        for rep in (0,1):
            for den in (2,4):
                memo={};values=[];first={}
                for j,(v,t)in enumerate(zip(z["actions"][h],z["tap"][h])):
                    k=v.tobytes(),int(t)
                    if k not in memo:
                        a=episode(s,m,w[0],r,i,int(t),wrap(v),sub=den,rep=rep)
                        if den==2:np.testing.assert_array_equal(a["cmd"][:25],z["cmd"if t else "origin"][h])
                        if j!=1:
                            if t in first:np.testing.assert_array_equal(first[t],a["cmd"][:30])
                            else:first[t]=a["cmd"][:30]
                        memo[k]=a["y"];count+=1
                    values.append(memo[k])
                hist.append(values)
        y.append(hist)
    assert np.isfinite(y).all()
    np.savez(out/"scored.npz",y=y);result(dict(root=r,parent=i,calls=count))
def report(out):
    statuses=[];scores=[];total=0
    for r,i in PEOPLE:
        t=tag(r,i);q=dep("x"+t)
        statuses.append(dict(np.load(dep(t)/"locked.npz")))
        scores.append(np.load(q/"scored.npz")["y"])
        total+=json.loads((q/"result.json").read_text())["calls"]
    d=packseq(statuses);y=np.stack(scores)
    pair=[("joint",k)for k in ALL if k not in ("hold","joint","matched_new","matched_old")]
    pair+=[("matched_new","matched_old"),("full","source"),("joint36","short"),("joint36","wide36")]
    s=tables(out,"field",y,ALL,pair,{"all":list(range(1,len(ALL))),"primary":[ALL.index(k)for k in ("joint","fraction","short","wide","nr")]})
    adjust(out,"d3")
    b=y[:,:,:,:1];burden=((y[...,16:]-b[...,16:])>1.e-7).any(2)
    a=ALL.index("fraction")
    moves=d["actions"];rows=[]
    for i,k in enumerate(ALL):
        changed=abs(moves[:,:,i]-moves[:,:,a]).max((-2,-1))>1.e-10
        dosage=abs(moves[:,:,i]).max((-2,-1))
        before=burden[:,:,a];after=burden[:,:,i]
        q=s["joint"][:,i];p=s["joint"][:,a]
        rows.append(dict(method=k,n=len(q),histories=3*len(q),changed=changed.sum(),active=(dosage>1.e-10).sum(),
            mean_mrad=dosage.mean()*1000.,risk_resolved=(changed&(before&~after).any(-1)).sum(),
            risk_added=(changed&(~before&after).any(-1)).sum(),risk_redistributed=(changed&(before&~after).any(-1)&(~before&after).any(-1)).sum(),
            recovered=(q&~p).sum(),lost=(p&~q).sum()))
    export(out/"transfer.csv",rows)
    pr=d["proof"]
    export(out/"solver.csv",[dict(method=k,histories=432,valid=int(pr[:,:,j,0].sum()),maxerr=float(pr[:,:,j,2].max()))for j,k in enumerate(EXTRA)])
    result(dict(n=len(y),roots=ROOTS,policies=len(ALL),logical=len(y)*12*len(ALL),calls=total,
       taps=int((d["tap"][:,:,a]>0).sum()),same_budget=int(d["equivalent"].sum()),
       maxgap=float(d["gap"].max()),valid=int(pr[...,0].sum()),solved=pr[...,0].size))
def plan():
    jobs={}
    for r,i in PEOPLE:
        k=tag(r,i);jobs[k]=Task("mx_wdtrial.py",("plan",r,i),files=TRAIN)
        jobs["x"+k]=Task("mx_wdtrial.py",("score",r,i),(k,))
    jobs["summary"]=Task("mx_wdtrial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:dict(plan=lock,score=score)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
