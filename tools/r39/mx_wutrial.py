"""Does separating the command anchor improve unseen closed loop performance?
Separately registered continuous plans. The reference and execution scorer are imported without changes."""
from mx_wdtrial import (system,precommit,gate_model,request,load as wa,inputs,predict,prior,step,nominal,old,
   setup,packseq,tag,tables,adjust,export,matched,solve,smaller,sw_sample,score,feasible)
from mx_wtbasis import SOURCES,neural,local
from wt_limit import factors,anchor,sim
from zk_forecast import flags
from wa_fields import safe,length
from mx_flow import Task,DIR,dep,result,verify
from pathlib import Path
import os,sys,json,numpy as np
ROOTS=(4290031,4290032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
METHODS=("previous","common","slope","both","primary","physical","force_only","motor_only","prior","gru","homogeneous")
OPTIONS=("hold","nr","wide","source","fraction","short",*METHODS,"primary36","previous36","same_old","same_new",
          "require","fallback","extra_previous")
SRC=SOURCES+("mx_wutrial.py","wt_limit.py","mx_wtbasis.py",DIR/"wtgrade/summary/done.json",
    DIR/"wdtrial/summary/done.json",DIR/"wtbasis/summary/done.json",DIR.parents[1]/"work/experiments/r39/wu_protocol.md")
def channels(x,w,L,coupled,recurrent):
    y,T=neural(x,coupled);r,R=neural(x,recurrent)
    U=x["ref"][:,43:49];J=x["W"][:,43:49].reshape(234,60)
    g0,D0,*_=factors(w,x,U,True)
    g1,D1,*_=factors(w,x,y)
    ga,Da,*_=factors(w,x,x["corrected"][:,43:49])
    gr,Dr,*_=factors(w,x,r)
    H=g0@L
    gap=abs(g0-x["response"][0]).max();assert gap<1.e-7 and abs(g0-D0@J).max()<1.e-6
    slope=D0@T;common=D1@J;both=D1@T
    value=both.copy();value[6:18]=slope[6:18]
    f=g0.copy();f[:6]=both[:6]
    a=g0.copy();a[6:]=both[6:]
    delta=dict(previous=g0,common=common,slope=slope,both=both,primary=value,
             physical=g1,force_only=f,motor_only=a,prior=ga,gru=Dr@R,homogeneous=both)
    assert tuple(delta)==METHODS
    return {k:safe(t@L)-safe(H)for k,t in delta.items()},anchor(w,y)[0],gap
def exchange(q,z,name):
    if name=="previous":return q
    # Preserve the previous field's sampled deviations, except in the explicit point-estimate control.
    if name=="homogeneous":q=q.mean(0,keepdims=True)
    v=q+.5*z
    return v/np.maximum(1.,length(v)[...,None])
def choices(ctx,x,C,b,c,A,d,q,B,R):
    w=ctx[0][0];L=c["L"][:,12:]
    f,forecast,gap=channels(x,w,L,B,R)
    m={};raw={};valid=[]
    for k,j in f.items():
        v,ok=step(ctx,b,c,A,d,exchange(q,j,k));valid.append(ok["valid"])
        raw[k]=v;m[k]=smaller(ctx,v,.65)
    base=sim(forecast)["y"];past=ctx[0][2]
    def additional(v):
        return bool(v.any()and feasible(flags(sim(forecast,v)["y"],base,past)))
    u=m["primary"];o=m["previous"];p=additional(u);a=additional(o)
    oldz,newz,exact=matched(ctx,o,u)
    out=[*m.values(),smaller(ctx,raw["primary"],.36),smaller(ctx,raw["previous"],.36),oldz,newz,
              u if p else u*0.,u if p else o,o if a else o*0.]
    assert abs(abs(newz).max()-abs(oldz).max())<1.e-10
    return out,dict(solver=valid,extra=np.array([p,a],int),match=int(exact),check=gap)
def locked(s,r,i,m,w,n,reader,B,C,gate,net,R):
    take=precommit(s,m,w,r,i,gate)[0];tap=int(take[-1])*2
    agent,base,pref=nominal(s,m,w,r,i);nr=old(agent,pref,m)[0]
    ctx,H,b,c,obs=system(s,m,w,r,i,tap,n,reader,B,C)
    np.testing.assert_array_equal(take,request(obs,gate)[0])
    A,d,err,z=prior(ctx,b,c)
    wide=solve(ctx,{"G":H[0]},mode="wide")["z"]
    q=predict(inputs(ctx[-1]),net)[0,0]
    programs=[np.zeros_like(z),nr,wide,z,smaller(ctx,z,.65),smaller(ctx,z,.36)]
    items,info=choices(ctx,ctx[-1],C,b,c,A,d,q,B,R)
    moves=np.stack(programs+items)
    assert not moves[2:,:5].any()and np.isfinite(moves).all()
    assert moves.shape==(len(OPTIONS),39,6)and abs(moves).max()<=.005001
    doses=np.full(len(OPTIONS),tap);doses[:2]=0
    return dict(actions=moves,tap=doses,cmd=obs["cmd"],origin=base["cmd"],gap=err,**info)
def lock(r,i,out):
    m,ws,n,read,b,c=setup();gate=gate_model()
    net=wa("joint");h=local("recurrent");s=sw_sample(r,i)
    d=packseq([locked(s,r,i,m,w[0],n,read,b,c,gate,net,h)for w in ws])
    np.savez(out/"locked.npz",**d)
    result(dict(root=r,parent=i,methods=OPTIONS))
def report(out):
    data=[];values=[];amount=0
    for r,i in POP:
        t=tag(r,i);p=dep("x"+t)
        data.append(dict(np.load(dep(t)/"locked.npz")))
        values.append(np.load(p/"scored.npz")["y"])
        amount+=json.loads((p/"result.json").read_text())["calls"]
    d=packseq(data);y=np.stack(values)
    pair=[("primary",k)for k in OPTIONS[1:]if k not in ("primary","same_old","same_new")]
    pair.extend([("same_new","same_old"),("primary36","previous36"),("previous","fraction")])
    s=tables(out,"wire",y,OPTIONS,pair,{"all":list(range(1,len(OPTIONS))),"four":[OPTIONS.index(k)for k in METHODS[:4]]})
    adjust(out,"u3")
    rows=[]
    a=OPTIONS.index("previous")
    for j,k in enumerate(OPTIONS):
        u=d["actions"][:,:,j];delta=abs(u-d["actions"][:,:,a]).max((-2,-1))
        rows.append(dict(method=k,n=len(y),histories=3*len(y),
                 movement=int((abs(u).max((-2,-1))>1.e-10).sum()),changed=int((delta>1.e-10).sum()),
                 mean_mrad=abs(u).max((-2,-1)).mean()*1000.,gap_mrad=delta.mean()*1000.,
                 wins=int((s["joint"][:,j]&~s["joint"][:,a]).sum()),lost=int((~s["joint"][:,j]&s["joint"][:,a]).sum())))
    export(out/"moves.csv",rows)
    result(dict(n=len(y),roots=ROOTS,controllers=len(OPTIONS),logical=int(len(y)*12*len(OPTIONS)),calls=amount,
       interventions=int((d["tap"][:,:,a]>0).sum()),same_budget=int(d["match"].sum()),
       anchor_error=d["check"].max(),old_gap=d["gap"].max(),valid=int(d["solver"].sum()),total=int(d["solver"].size),
       fifth_screen=d["extra"].sum((0,1)).tolist()))
def plan():
    jobs={}
    for r,i in POP:
        t=tag(r,i);jobs[t]=Task("mx_wutrial.py",("lock",r,i),files=SRC)
        jobs["x"+t]=Task("mx_wutrial.py",("score",r,i),(t,))
    jobs["summary"]=Task("mx_wutrial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:dict(lock=lock,score=score)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
