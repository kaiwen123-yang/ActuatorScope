"""Compare on-policy differences, calibration, and policy choices on unseen parents.
All weights and selectors are frozen before scoring. Each preparation uses its own hold."""
import numpy as np,os,sys,json
from pathlib import Path
from mx_flow import dep,result,Task
from qx_stats import export
from zq_select import RF,KINDS,SEEDS,DIR,verify,ensemble,tag,predict,options,choose,RULES
from zq_value import FIELDS,sources,data,targets,feature_batch,joint_contact,DRY
from kv_learn import setup
SF=RF+("mx_zqscore.py","qx_stats.py")
def pre(k,out):
    setup(51141)
    models=ensemble(k,"cuda")
    for part in ("cal","dev"):
        d=data(part,fields=[*FIELDS,"valid","score"])
        f=feature_batch(d)
        z=predict(f,models,"cuda")
        assert np.isfinite(z["change"]).all()and not z["change"][:,0].any()
        chosen=np.stack([choose(d,f,z,rule)for rule in RULES],-1)
        assert (chosen<10).all()
        np.savez(out/(part+".npz"),**z,chosen=chosen)
    result(dict(kind=k))
def stats(y,z,valid,w):
    a=np.where(valid)
    v=y["change"][a];ref=z["change"][a]
    levels=y["common"][w]-z["common"][w]
    diff=v-ref;risk=z["rise"][a][:,6:];truth=y["rise"][a][:,6:]
    rise=risk>=.5;miss=truth*(~rise);false=(1.-truth)*rise
    rms=lambda x:float(np.sqrt((x*x).mean()))
    p=z["label"][a];target=y["label"][a]
    brier=lambda p,t:float((t*(1.-p)**2+(1.-t)*p**2).mean())
    return dict(policies=len(a[0]),level_N=rms(levels[:,0]),full_N=rms(diff[:,0]),slide_N=rms(diff[:,1]),
        current_A=rms(diff[:,6:12]),torque_Nm=rms(diff[:,12:18]),peak_A=rms(diff[:,18:24]),
        peak_Nm=rms(diff[:,24:30]),miss_rate=miss.sum()/max(1.,truth.sum()),
        false_rate=false.sum()/max(1.,(1.-truth).sum()),brier=brier(risk,truth),
        joint_brier=brier(p[:,2],target[:,2]),high_brier=brier(p[:,3],target[:,3]),
        rise=int(2*truth.sum()),miss=int(2*miss.sum()),other=int(2*(1.-truth).sum()),false=int(2*false.sum()))
def verdicts(v,base):
    z=joint_contact(v,base)
    return dict(task=int(z["task"].all(-1).sum()),joint=int(z["joint"].all(-1).sum()),
       high=int(z["over5"].any(-1).sum()),large=int((z["joint"]&((base[...,1]-v[...,1])>.01)).all(-1).sum()),
       full_N=(base[...,0]-v[...,0]).mean(),slide_N=(base[...,1]-v[...,1]).mean())
def score(out):
    hist=[];rows=[];controls=[];unc=[]
    for k in KINDS:
        for j in SEEDS:hist.append(json.loads((verify(DIR/"zqrisk"/tag(k,j))/"result.json").read_text()))
    for part in ("cal","dev"):
        d=data(part,fields=[*FIELDS,"valid","score"])
        f=feature_batch(d);a=options(d)
        lab=data(part,True,["y"])["y"];n=len(lab)
        assert lab.shape==(n,2,2,13,40)
        y=targets(lab);mask=np.arange(n*2)//2
        predictions={k:dict(np.load(dep(k)/(part+".npz")))for k in KINDS}
        for k in ("central","tangent","triple","ref"):
            dif=f[k];change=dif>DRY
            force=(dif[...,:2]<-DRY).all(-1);joint=force&~change[...,2:].any(-1)
            high=(dif[...,6:]>f["anchor"][:,None,6:]*.05+DRY).any(-1)
            predictions[k]=dict(change=dif,common=f["anchor"],rise=change.astype(float),
                             label=np.stack([force,force&~change[...,2:6].any(-1),joint,high,joint&(-dif[...,1]>.01)],-1).astype(float))
        for group,parent in [("all",np.arange(n)),("novel",np.flatnonzero(np.arange(n)%4>=2))]:
            if group=="novel"and part=="cal":continue
            w=np.isin(mask,parent)
            for panel,valid in [("valid",np.pad(a,((0,0),(0,3)))),("pool",np.broadcast_to(np.arange(13)>0,(2*n,13)))]:
                for k,z in predictions.items():
                    rows.append(dict(part=part,group=group,scope=panel,model=k,n=len(parent),**stats(y,z,valid&w[:,None],w)))
            for k in KINDS:
                z=predictions[k]
                for j,rule in enumerate(RULES):
                    if k!="joint"and rule!="rank":continue
                    choice=z["chosen"][:,j].reshape(n,2)
                    r=np.take_along_axis(lab,choice[:,:,None,None,None],axis=3)[:,:,:,0]
                    for arm in (0,1):
                        v=r[parent,arm];b=lab[parent,0,:,0]
                        controls.append(dict(part=part,group=group,model=k,rule=rule,arm=arm,n=len(parent),
                          select=int((choice[parent,arm]!=0).sum()),**verdicts(v,b)))
            # Paired per-parent contrast on identical actions, before choosing the best.
            anchor=predictions["joint"];t=y["rise"][:,:10,6:]
            for k,z in predictions.items():
                if k=="joint":continue
                p=anchor["rise"][:,:10,6:];q=z["rise"][:,:10,6:]
                ds=p*p-q*q-2.*t*(p-q)
                x=(ds.mean(-1)*a).reshape(n,-1).sum(1)/a.reshape(n,-1).sum(1).clip(1)
                sample=parent[a.reshape(n,-1).any(-1)[parent]]
                val=x[sample];rng=np.random.default_rng(51155)
                lo,hi=np.quantile(val[rng.integers(0,len(val),(10000,len(val)))].mean(1),[.025,.975])
                unc.append(dict(part=part,group=group,ref=k,n=len(val),delta=val.mean(),low=lo,high=hi))
    export(out/"training.csv",hist);export(out/"metrics.csv",rows)
    export(out/"choices.csv",controls);export(out/"pairs.csv",unc)
    result(dict(models=len(hist),steps=sum(h["steps"]for h in hist),metrics=len(rows),controls=len(controls)))
def plan():
    src=SF+sources("cal")+sources("dev")
    jobs={k:Task("mx_zqscore.py",(k,),files=src,gpu=4800)for k in KINDS}
    jobs["summary"]=Task("mx_zqscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":score(out)
    else:pre(k,out)
