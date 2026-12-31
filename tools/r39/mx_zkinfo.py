"""Readout calibration and the price of each attempted measurement, on held development parents."""
import numpy as np,os,json,sys
from pathlib import Path
from mx_zkstate import ensemble,predict,inputs,truth,SPLITS,STATEFILES,KINDS,INIT,label,read,TAPS
from mx_flow import Task,dep,DIR,result,verify_graph
from qx_stats import export,receipt
from dx_contactctl import joint_contact
def forecast(k,out):
    nets=ensemble(k)
    for split in ("tune","dev1","dev2"):
        d=read(split,"legal");mu,sd=predict(d,nets,"cuda")
        assert np.isfinite(mu).all()and (sd>0).all()
        np.savez(out/(split+".npz"),mu=mu,sd=sd)
    result(dict(method=k))
def grade(out):
    rows=[];effects=[];series=[];conf={}
    for split in ("tune","dev1","dev2"):
        d=read(split,"legal");t=read(split,"truth");y=truth(d,t)
        assert y.shape==(SPLITS[split][1],6,55)
        tails={}
        for k in KINDS:
            with np.load(dep(k)/(split+".npz")) as f:
                mu=f["mu"].astype(float);sd=f["sd"].astype(float)
            if split=="tune":
                conf[k]=np.quantile(abs(y-mu)/sd,.9,axis=0)
            scaled=sd*conf[k][None]
            # An affine correction can improve the mean without resolving a mechanism direction.
            e=mu-y
            tags=np.digitize(y[...,-1],[-.045,.045]);p=np.digitize(mu[...,-1],[-.045,.045])
            for j,n in enumerate(TAPS):
                rms=lambda v:float(np.sqrt(np.square(v).mean()))
                rows.append(dict(set=split,method=k,tap=n,n=len(y),gain=rms(e[:,j,:6]),
                      class_hit=int((tags[:,j]==p[:,j]).sum()),cover90=np.mean(abs(e[:,j,:6])<=scaled[:,j,:6]),
                      halfwidth=scaled[:,j,:6].mean(),height_mm=rms(e[:,j,6]),logk=rms(e[:,j,7]),
                      force_N=rms(e[:,j,-2]),anchor_force_N=rms(y[:,j,-2]),
                      rotor_mrad=rms(e[:,j,11:17])*1000,base_rotor_mrad=rms(y[:,j,11:17])*1000))
            tails[k]=(mu,sd)
        v=t["y"];diff=v-v[:,:1];z=joint_contact(v,v[:,:1])
        for j,n in enumerate(TAPS):
            effects.append(dict(set=split,tap=n,n=len(v),force_gain_N=-diff[:,j,0].mean(),slide_gain_N=-diff[:,j,1].mean(),
                               over5=int(z["over5"][:,j].sum()),joint=int(z["joint"][:,j].sum()),task=int(z["task"][:,j].sum())))
        for k,(mu,sd)in tails.items():
            errs=np.mean(abs(mu[...,:6]-y[...,:6]),-1)
            item=np.stack([errs[:,0:1]-errs,-diff[...,0],-diff[...,1],z["over5"].astype(float)],-1);series.append((k,split,item))
    pairs=[]
    for k in KINDS:
        a=np.concatenate([v for tag,split,v in series if tag==k and split!="tune"])
        rng=np.random.default_rng(48291)
        K=np.hstack([rng.multinomial(72,np.ones(72)/72,size=10000)for _ in range(2)])/144.
        for i,tap in enumerate(TAPS):
            for q,m in enumerate(("gain_mae_reduction","full_gain_N","slide_gain_N","over5")):
                d=a[:,i,q];lo,hi=np.quantile(K@d,[.025,.975])
                pairs.append(dict(method=k,tap=tap,metric=m,n=144,mean=d.mean(),low=lo,high=hi))
    for k,z in [("quality",rows),("cost",effects),("pairs",pairs)]:export(out/(k+".csv"),z)
    np.savez(out/"scale.npz",**conf)
    result(dict(arms=TAPS,inputs=SPLITS,modes=KINDS,parents=144))
def plan():
    files=receipt("zkstate")+receipt("zkbench")+STATEFILES+("qx_stats.py",)
    jobs={k:Task("mx_zkinfo.py",(k,),files=files,gpu=4000)for k in KINDS}
    jobs["summary"]=Task("mx_zkinfo.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade(out)
    else:forecast(k,out)
