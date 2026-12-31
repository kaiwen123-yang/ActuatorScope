"""Preserve the learned marginal fields. Change which axes experience their worst future simultaneously."""
from mx_whfit import predict as conditioned,load as uncertainty
from mx_whfit import SEEDS as HSEEDS,name as hkey
from mx_whprop import design,series
from wa_fields import goals,unit,length
from wa_solver import shuffle,action
from jx_episode import NOISE
from mx_wdtrial import (TRAIN,system,precommit,gate_model,load as wa,inputs,predict,prior,step,
       nominal,old,setup,packseq,tag,tables,adjust,export,matched,solve,smaller,sw_sample,score)
from mx_flow import Task,DIR,dep,result,verify
from pathlib import Path
import numpy as np,os,json,sys
ROOTS=(4260031,4260032)
POP=tuple((v,k)for v in ROOTS for k in range(72))
GROUPS=(np.arange(6),*(np.arange(6+j,30,6)for j in range(6)))
assert sorted(np.concatenate(GROUPS).tolist())==list(range(30))
METHODS=("previous","shuffled","independent_axes","physical","aligned","pointwise","paired_field","virtual","mixed")
OPTIONS=("hold","nr","wide","source","fraction","short",*METHODS,"previous36","aligned36","same_old","same_new")
SRC=TRAIN+("mx_wjtrial.py","mx_whprop.py","wh_joint.py","mx_whfit.py",DIR/"whgrade/summary/done.json",
      DIR/"wdtrial/summary/done.json",*tuple(DIR/"whfit"/hkey("aligned",k)/"done.json"for k in HSEEDS))
def rearrange(q,v,source=None,individual=False):
    # Only complete 48-coordinate rows are moved. No actual outcome influences the ranks.
    new=np.empty_like(q)
    g=tuple([np.array([i])for i in range(30)])if individual else GROUPS
    rng=np.random.default_rng(63397)
    def order(a,c):
        risk=(a[:,c]@v+.05*length(a[:,c])).max(1)
        return np.argsort(risk,kind="stable")
    for c in g:
        ix=order(q,c)
        dest=rng.permutation(len(q))if source is None else order(source,c)
        new[dest[:,None],c]=q[ix[:,None],c]
    return new
def candidates(ctx,q,learned,a,d):
    extra=np.random.default_rng(63391).normal(size=(6,39,12))*NOISE
    tests=np.concatenate((design(),extra,-extra))
    s=series(ctx[0][0],ctx[-1]["h"],ctx[0][2],tests)
    new=inputs(ctx[-1])
    Z=goals(s[None,None],new["L"])
    u=conditioned(new,Z,learned,average=True)[0,0]
    old=action(a,d,None,0.)[0]
    v=unit(old)if old.any()else unit(d)
    field=rearrange(q,v,u)
    y=q.mean(0,keepdims=True)+.55*(u-u.mean(0,keepdims=True))
    y=y/np.maximum(1.,length(y)[...,None])
    items=dict(previous=q,shuffled=shuffle(q),independent_axes=rearrange(q,v),
      physical=rearrange(q,v,Z[0,0]),aligned=field,pointwise=rearrange(q,v,u,True),paired_field=u,virtual=Z[0,0],mixed=y)
    assert tuple(items)==METHODS
    delta=0.
    for kind in METHODS[:6]:
        # Exact equality as multisets of row vectors, including zero responses.
        for j in range(30):
            assert sorted(a.tobytes()for a in items[kind][:,j])==sorted(a.tobytes()for a in q[:,j])
        delta=max(delta,float(abs(items[kind].mean(0)-q.mean(0)).max()))
    assert delta<1.e-12
    spread=max(abs(field-q).max(),0.)
    return items,delta,spread
def locked(s,r,i,m,w,n,reader,B,C,gate,net,h):
    take=precommit(s,m,w,r,i,gate)[0]
    tap=int(take[-1])*2
    agent,base,pref=nominal(s,m,w,r,i);nr=old(agent,pref,m)[0]
    ctx,H,b,c,obs=system(s,m,w,r,i,tap,n,reader,B,C)
    A,d,err,z=prior(ctx,b,c)
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    q=predict(inputs(ctx[-1]),net)[0,0]
    bank,delta,spread=candidates(ctx,q,h,A,d)
    programs=[np.zeros_like(z),nr,wide,z,smaller(ctx,z,.65),smaller(ctx,z,.36)]
    seen={};count=0
    for k in METHODS:
        v,hint=step(ctx,b,c,A,d,bank[k])
        count+=int(hint["valid"])
        seen[k]=v
        candidate=smaller(ctx,v,.65)
        programs.append(candidate)
    oldz=programs[OPTIONS.index("previous")];newz=programs[OPTIONS.index("aligned")]
    before,after,equal=matched(ctx,oldz,newz)
    programs.extend([smaller(ctx,seen[k],.36)for k in ("previous","aligned")]+[before,after])
    moves=np.stack(programs)
    assert not moves[2:,:5].any()and np.isfinite(moves).all()
    assert moves.shape==(len(OPTIONS),39,6)and abs(moves).max()<=.005001
    doses=np.full(len(OPTIONS),tap);doses[:2]=0
    return dict(actions=moves,tap=doses,cmd=obs["cmd"],origin=base["cmd"],gap=err,
           valid=count,unchanged=delta,spread=spread,match=int(equal))
def lock(r,i,out):
    m,ws,n,read,b,c=setup();gate=gate_model()
    net=wa("joint");h=uncertainty("aligned");s=sw_sample(r,i)
    data=packseq([locked(s,r,i,m,w[0],n,read,b,c,gate,net,h)for w in ws])
    np.savez(out/"locked.npz",**data)
    result(dict(root=r,parent=i,policies=OPTIONS))
def report(out):
    data=[];values=[];amount=0
    for r,i in POP:
        t=tag(r,i);p=dep("x"+t)
        data.append(dict(np.load(dep(t)/"locked.npz")))
        values.append(np.load(p/"scored.npz")["y"])
        amount+=json.loads((p/"result.json").read_text())["calls"]
    d=packseq(data);y=np.stack(values)
    pair=[("aligned",k)for k in OPTIONS[1:]if k not in ("aligned","same_old","same_new")]
    pair.extend([("same_new","same_old"),("aligned36","previous36"),("previous","fraction")])
    s=tables(out,"joint",y,OPTIONS,pair,{"all":list(range(1,len(OPTIONS))),"order":[OPTIONS.index(k)for k in METHODS[:6]]})
    adjust(out,"j3")
    rows=[]
    a=OPTIONS.index("previous")
    for j,k in enumerate(OPTIONS):
        u=d["actions"][:,:,j]
        delta=abs(u-d["actions"][:,:,a]).max((-2,-1))
        rows.append(dict(method=k,n=len(y),histories=3*len(y),
                 movement=int((abs(u).max((-2,-1))>1.e-10).sum()),changed=int((delta>1.e-10).sum()),
                 mean_mrad=abs(u).max((-2,-1)).mean()*1000.,gap_mrad=delta.mean()*1000.,
                 wins=int((s["joint"][:,j]&~s["joint"][:,a]).sum()),lost=int((~s["joint"][:,j]&s["joint"][:,a]).sum())))
    export(out/"moves.csv",rows)
    result(dict(n=len(y),roots=ROOTS,controllers=len(OPTIONS),logical=int(len(y)*12*len(OPTIONS)),calls=amount,
       interventions=int((d["tap"][:,:,a]>0).sum()),same_budget=int(d["match"].sum()),
       max_marginal_error=d["unchanged"].max(),old_gap=d["gap"].max(),valid=int(d["valid"].sum()),total=int(3*len(y)*len(METHODS))))
def plan():
    jobs={}
    for r,i in POP:
        t=tag(r,i);jobs[t]=Task("mx_wjtrial.py",("lock",r,i),files=SRC)
        jobs["x"+t]=Task("mx_wjtrial.py",("score",r,i),(t,))
    jobs["summary"]=Task("mx_wjtrial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:dict(lock=lock,score=score)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
