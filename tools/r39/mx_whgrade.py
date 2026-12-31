"""Check virtual-noise and teaching-noise predictions separately. All selection uses only synthetic draws."""
from mx_whfit import torch,setup,load,predict,name,SEEDS,KINDS,FIT
from wh_joint import data,refs,parts
from mx_wagrade import GF,GROUPS,fields,goals,measured,comparison,splits
from wa_metrics import score,independent
from mx_wvverify import variogram
from mx_flow import DIR,verify,Task,dep,result
from qx_stats import export
from pathlib import Path
import numpy as np,os,sys,json,csv
HF=FIT+GF+("mx_wagrade.py","mx_wvverify.py","mx_whgrade.py",DIR/"whfit/summary/done.json",
          *tuple(DIR/"whfit"/name(k,j)/"done.json"for k in KINDS for j in SEEDS))
def infer(k,out):
    setup(63131);models=load(k,"cuda");maxgap=0.
    for t in GROUPS:
        d=fields(t);h=data(t,False,d)
        q=predict(d,h,models,"cuda")
        assert q.shape==(len(h),2,36,30,48)and np.isfinite(q).all()
        u=predict(d,h[:,:,::-1].copy(),models,"cuda")
        reorder=u.reshape(len(h),2,3,12,30,48)[:,:,:,::-1].reshape(q.shape)
        maxgap=max(maxgap,float(abs(q-reorder).max()))
        np.savez(out/(t+".npz"),p=q.astype("f"))
    assert maxgap<1.e-5
    result(dict(mode=k,gap=maxgap))
def conditional(k,out):
    # A separate upper diagnostic: compare effects if one knew the exact future perturbation.
    setup(63133);models=load(k,"cuda")
    for t in GROUPS:
        d=fields(t)
        p=predict(d,data(t,True,d),models,"cuda",True)
        np.savez(out/(t+".npz"),p=p.astype("f"))
    result(dict(mode=k,privileged=True))
def centered(q):return q-q.mean(2,keepdims=True)
def oracle(t,Y,d):
    rows=[]
    for m in ("virtual",*KINDS):
        if m=="virtual":z=data(t,True,d).astype(float)
        else:z=np.load(dep("diagnostic"+m)/(t+".npz"))["p"].astype(float)
        assert z.shape==Y.shape
        for grp,u in (("all",slice(None)),("rms",slice(6,18)),("peak",slice(18,30)),("force",slice(0,2))):
            a=centered(Y[:,:,:,u]);b=centered(z[:,:,:,u])
            v=lambda q:np.mean(q*q)
            den=v(a)
            rows.append(dict(part=t,method=m,group=grp,n=len(Y),conditions=Y.shape[2],
                total=den,predicted=v(b),residual=v(a-b),shuffled=v(a-np.roll(b,1,axis=2)),
                aligned=1.-v(a-b)/den,cos=np.mean(a*b)/np.sqrt(den*v(b)),
                best_scalar=np.mean(a*b)/v(b)))
    return rows
def evaluate(t,out):
    d=fields(t);h=data(t,False,d).astype(float);X=d["probe"].astype(float)
    forecasts={"virtual":h}
    for k in ("joint","recurrent","marginal"):
        p=verify(DIR/"wapredict"/k)
        with np.load(p/(t+".npz"))as f:forecasts["old_"+k]=f["samples"].astype(float)
    for k in KINDS:
        with np.load(dep(k)/(t+".npz"))as f:forecasts[k]=f["p"].astype(float)
    forecasts["shuffled"]=independent(forecasts["aligned"])
    # No synthetic-scenario selection uses the following labels.
    Y=goals(measured(t),d["L"])
    m={}
    for k,z in forecasts.items():
        v=variogram(z,Y,X)
        q=score(z,Y,X)
        m[k]=dict(**q,**{"vs_"+t:f for t,f in v.items()})
    bench,compare=comparison(m,splits(t,len(Y)),"aligned",63141)
    export(out/"distribution.csv",bench);export(out/"pairs.csv",compare)
    export(out/"oracle.csv",oracle(t,Y,d))
    result(dict(part=t,methods=len(m),n=len(Y),future=Y.shape[2]))
def close(out):
    for key in ("distribution","pairs","oracle"):
        rows=[]
        for t in GROUPS:
            with open(dep("judge"+t)/(key+".csv"))as f:rows.extend(dict(q,part=t)for q in csv.DictReader(f))
        export(out/(key+".csv"),rows)
    result(dict(n=sum(json.loads((dep("judge"+t)/"result.json").read_text())["n"]for t in GROUPS),
       variants=len(KINDS),reversal_gap=max(json.loads((dep(k)/"result.json").read_text())["gap"]for k in KINDS)))
def plan():
    q={}
    files=HF+tuple(v for k in GROUPS for v in refs(k)+parts(k))
    for name0 in KINDS:q[name0]=Task("mx_whgrade.py",("infer",name0),files=files,gpu=5500)
    # All candidate predictions must be complete before differential validation can inspect matched draws.
    for name0 in KINDS:q["diagnostic"+name0]=Task("mx_whgrade.py",("conditional",name0),tuple(KINDS),gpu=4300)
    frozen=tuple(q)
    for t in GROUPS:q["judge"+t]=Task("mx_whgrade.py",("judge",t),frozen)
    q["summary"]=Task("mx_whgrade.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="summary":close(out)
    else:dict(infer=infer,conditional=conditional,judge=evaluate)[op](sys.argv[2],out)
