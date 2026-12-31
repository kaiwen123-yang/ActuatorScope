"""Full A x B x C under two information regimes. Crossed interventions are diagnostic policies.
The causal 19-packet guard selects the primary branch. Outcome measurements are generated in other processes."""
from wy_policy import (OPTIONS,ARMS,EXTRA,package,commit,packseq,np)
from mx_wdtrial import TRAIN,tag,score,tables,adjust,export,sw_sample
from mx_wyfit import F,SEEDS,KINDS,name
from mx_flow import DIR,Task,verify,dep,result
from pathlib import Path
import json,sys,os
ROOTS=(4320031,4320032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
SRC=tuple(dict.fromkeys(TRAIN+F+("mx_wytrial.py","wy_policy.py","mx_zrearly.py","mx_wyfit.py","mx_wykernel.py",
  DIR.parents[1]/"work/experiments/r39/wy_control.md",DIR/"wyfit/summary/done.json",
  *tuple(DIR/"wyfit"/name(k,j)/"done.json"for k in KINDS for j in SEEDS))))
def lock(r,i,out):
    m,ws,b=package();s=sw_sample(r,i)
    d=packseq([commit(s,m,w[0],r,i,b)for w in ws])
    np.savez(out/"locked.npz",**d)
    result(dict(root=r,parent=i,methods=OPTIONS,decisions=len(ws),valid=int(d["solved"].sum())))
def effects(y,m,d,out):
    I=OPTIONS.index;rng=np.random.default_rng(64819)
    W=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for r in ROOTS])/144.
    rows=[];factors=[];gap=0.
    for h in ("task","joint","large","over5","slide_N","full_N"):
        def at(a,k):return m[h][:,I(a+"_"+k)].astype(float)
        def append(control,label,values):
            lo,hi=np.quantile(W@values,[.025,.975])
            rows.append(dict(metric=h,component=control,effect=label,n=len(values),mean=values.mean(),
                       low=lo,high=hi,lower=(values< -1.e-10).sum(),higher=(values>1.e-10).sum()))
        for k in ARMS:
            net=at("pulse",k)-at("natural",k)
            masked=at("pulse_blind",k)-at("blind",k)
            extra=(at("pulse",k)-at("pulse_blind",k))-(at("natural",k)-at("blind",k))
            gap=max(gap,float(abs(net-extra-masked).max()))
            for label,z in (("A_net",net),("A_masked",masked),("A_response",extra)):append(k,label,z)
        for a in ("natural","pulse","blind","pulse_blind"):
            v,b,c,u=[at(a,k)for k in ARMS]
            for label,z in (("B_on_old",b-v),("B_on_new",u-c),("C_on_old",c-v),("C_on_new",u-b),
                            ("interaction",u-b-c+v)):append(a,label,z)
    assert gap<1.e-8
    for key in OPTIONS:
        j=I(key);x=d["actions"][:,:,j]
        delta=abs(x-d["actions"][:,:,I("previous")]).max((-2,-1))
        factors.append(dict(method=key,active=(abs(x).max((-2,-1))>1.e-10).sum(),changed=(delta>1.e-10).sum(),
          dose_mrad=1000.*abs(x).max((-2,-1)).mean(),tap=(d["tap"][:,:,j]>0).sum()))
    export(out/"components.csv",rows);export(out/"movement.csv",factors)
    return gap
def report(out):
    data=[];values=[];amount=0
    for r,i in GRID:
        t=tag(r,i);p=dep("x"+t)
        data.append(dict(np.load(dep(t)/"locked.npz")))
        values.append(np.load(p/"scored.npz")["y"])
        amount+=json.loads((p/"result.json").read_text())["calls"]
    d=packseq(data);y=np.stack(values);I=OPTIONS.index
    pair=[("primary",k)for k in OPTIONS[1:]if k not in ("primary","same_old","same_new")]
    pair.extend([("same_new","same_old"),("pulse_joint","natural_joint"),("natural_joint","natural_model")])
    menus={"all":list(range(1,len(OPTIONS))),"deploy":[I(k)for k in ("short","previous","wide","primary","direct","recurrent")],
        "causal":[I(k)for k in ("natural_joint","pulse_joint","natural_original","pulse_original")]}
    m=tables(out,"integrated",y,OPTIONS,pair,menus);adjust(out,"y3")
    closure=effects(y,m,d,out)
    for t,v in (("primary","joint"),("previous","original")):
        sel=np.where(d["choice"][:,:,-1,None,None],y[:,:,:,I("pulse_"+v)],y[:,:,:,I("natural_"+v)])
        assert abs(sel-y[:,:,:,I(t)]).max()<1.e-9
    result(dict(n=len(y),roots=ROOTS,controllers=len(OPTIONS),logical=int(len(y)*12*len(OPTIONS)),calls=amount,
        probes=d["choice"].sum((0,1)).tolist(),same_budget=int(d["matched"].sum()),clock_gap=d["prior"].max(),
        pose_change=float(d["change"].max()),effect_change=float(d["effect"].max()),closure=closure,
        valid=int(d["solved"].sum()),programs=int(d["programs"].sum())))
def plan():
    jobs={}
    for r,i in GRID:
        t=tag(r,i);jobs[t]=Task("mx_wytrial.py",("lock",r,i),files=SRC)
        jobs["x"+t]=Task("mx_wytrial.py",("score",r,i),(t,))
    jobs["summary"]=Task("mx_wytrial.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:dict(lock=lock,score=score)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
