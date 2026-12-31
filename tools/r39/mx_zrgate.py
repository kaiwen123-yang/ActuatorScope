"""Seal out-of-sample decisions before looking at diagnostic labels. Decompose control and information."""
from zr_gate import *
from mx_flow import Task,dep,result
from pathlib import Path
import os,sys,json
from qx_stats import export
def lock(out):
    f,t=read("fit"),read("tune");d=read("dev",False)
    rows=[];arr=[];estimates=[]
    for rule in RULES[1:]:
        model,scores=fit(f,t,rule);flag,Q=decide(model,d["h"],d["aux"])
        np.savez(out/(rule+".npz"),**model)
        arr.append(flag);estimates.append(Q)
        rows.append(dict(rule=rule,linear=int(model["linear"]),ridge=model["reg"],criterion=min(scores),
           always=len(flag),tracking=int(flag[:,2].sum()),info=int(flag[:,3].sum()),guard=int(flag[:,4].sum())))
    np.savez(out/"flags.npz",flag=arr,est=estimates)
    export(out/"decision.csv",rows)
    result(dict(fit=len(f["h"]),tune=len(t["h"]),dev=len(d["h"]),input_last=18))
def score(out):
    d=read("dev");locked=np.load(dep("lock")/"flags.npz")["flag"]
    r=[];tbl=[];measure=[];n=len(d["h"]);index=np.arange(n)
    rng=np.random.default_rng(51241)
    weights=rng.multinomial(n,np.full(n,1./n),size=16000)/n
    y=d["y"];original=y[:,0,:,0,0]
    for b in (0,1):
        for fresh in (0,1):
            shift=d["mu"][:,b,fresh,-1]
            cl=lambda a:np.where(a<-.045,1,np.where(a>.045,2,0))
            measure.append(dict(arm=b,read=fresh,n=n,gain_mae=abs(shift-d["gain"]).mean(),
                    class_correct=int((cl(shift)==cl(d["gain"])).sum())))
    for j,rule in enumerate(RULES[1:]):
        gate=dict(np.load(dep("lock")/(rule+".npz")))
        np.testing.assert_array_equal(locked[j],decide(gate,d["h"],d["aux"])[0])
        target=contrasts(d,rule)
        raw=y[:,:,:,:,j+1]
        for h,name in enumerate(ARMS):
            use=locked[j,:,h].astype(int)
            choice=raw[index,use]
            for readout in (0,1):
                u=choice[:,:,readout]
                z=joint_contact(u,original)
                diff=original-u
                r.append(dict(rule=rule,policy=name,read=readout,n=n,active=int(use.sum()),
                    task=int(z["task"].all(1).sum()),joint=int(z["joint"].all(1).sum()),
                    large=int((z["joint"]&(diff[:,:,1]>.01)).all(1).sum()),
                    high=int(z["over5"].any(1).sum()),full_N=diff[:,:,0].mean(),slide_N=diff[:,:,1].mean()))
            passive=raw[:,0].mean(1);active=choice.mean(1)
            mech=original.mean(1)-y[index,use,:,0,0].mean(1)
            before=passive[:,0]-active[:,0];net=passive[:,1]-active[:,1]
            Ip=active[:,0]-active[:,1];In=passive[:,0]-passive[:,1];extra=Ip-In
            assert abs(net-before-extra).max()<1.e-9
            for t,c in enumerate(("full","slide")):
                for label,v in (("net",net),("extra",extra),("model_and_prep",before),("mechanical",mech),
                                ("reading",Ip),("natural_reading",In)):
                    values=v[:,t]
                    lo,hi=np.quantile(weights@values,[.025,.975])
                    tbl.append(dict(rule=rule,policy=name,cost=c,metric=label,n=n,active=int(use.sum()),
                             mean_N=values.mean(),lower=lo,upper=hi,positive=int((values>1.e-7).sum()),
                             negative=int((values< -1.e-7).sum())))
    export(out/"value.csv",tbl);export(out/"control.csv",r);export(out/"gain.csv",measure)
    result(dict(roots=GROUP,n=n,weights=len(weights),effects=len(tbl),controls=len(r)))
def plan():
    f=GF+("qx_stats.py",)+files(("fit","tune"))+tuple(DIR/"zrlate"/("pre"+v)/"done.json"for v in batches("dev"))
    return {"lock":Task("mx_zrgate.py",("lock",),files=f),
            "summary":Task("mx_zrgate.py",("score",),("lock",),files=files(("dev",)))}
if __name__=="__main__":
    dict(lock=lock,score=score)[sys.argv[1]](Path(os.environ["MX_OUT"]))
