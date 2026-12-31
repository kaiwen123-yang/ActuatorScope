"""Frozen comparisons for new actions, transfer mechanism and slot amplitude."""
from mx_zlfit import FL,MODES,SEEDS,models,design,torch,setup,tensors,read,window
import numpy as np,sys,os
from pathlib import Path
from mx_flow import Task,DIR,verify,dep,result
from qx_stats import export,receipt
TAGS=("physical",*MODES)
METRICS=("F_N","I_A","T_Nm","U_mrad","dF_N","dI_A","dT_Nm","dU_mrad",
         "iF_N","iI_A","iT_Nm","iU_mrad","dslide_N","dIrms_A","dTrms_Nm","dIpeak_A","dTpeak_Nm",
         "per_parent_miss","per_parent_false")
@torch.no_grad()
def forecast(nets,d,dev="cuda"):
    return np.mean([net(*tensors(design(d,s),dev))[0].cpu().numpy()for net,s in nets],axis=0)
def infer(k,out):
    setup(49201);nets=models(k,"cuda")
    for split in ("cal","dev"):
        d=read(split)
        q=forecast(nets,d);assert np.isfinite(q).all()
        np.savez(out/(split+".npz"),pred=q)
    result(dict(kind=k,n=72))
def evaluate(pred,y,choice):
    # All channels of a parent remain together, including the two mechanism branches.
    v=pred[:,:,[0,*choice]].astype(float);t=y[:,:,[0,*choice]].astype(float)
    e=v-t;d=e[:,:,1:]-e[:,:,:1];it=d[:,1]-d[:,0]
    rms=lambda x:np.sqrt((x*x).reshape(len(x),-1).mean(1))
    fields=lambda x:[rms(x[...,sl])*unit for sl,unit in ((0,1.),(slice(3,9),1.),(slice(9,15),1.),(slice(43,49),1000.))]
    windows=lambda u:window(torch.as_tensor(u)).numpy()
    change=lambda v:v[:,:,1:]-v[:,:,:1]
    a=change(windows(v));b=change(windows(t));gap=a-b
    # Compare suffix signs. RMS coordinates ignore the already shared past, peaks do not.
    up=b[...,5:]>1.e-7;pred_up=a[...,5:]>1.e-7
    positive=up.sum((1,2,3));other=(~up).sum((1,2,3))
    false=(pred_up&~up).sum((1,2,3));miss=(~pred_up&up).sum((1,2,3))
    return np.stack([*fields(e),*fields(d),*fields(it),
        *[rms(gap[...,q])for q in (1,slice(5,11),slice(11,17),slice(17,23),slice(23,29))],
        miss/positive.clip(1),false/other.clip(1)],1),np.stack([miss,positive,false,other],1)
def score(out):
    estimates=[];contrasts=[];rho=np.random.default_rng(49211)
    for split in ("cal","dev"):
        x=read(split)["virtual"];y=read(split,teacher=True)["truth"];n=len(x)
        modes=[x,*[np.load(dep(k)/(split+".npz"))["pred"]for k in MODES]]
        for scope,idx in [("all",list(range(1,7))),("actual_sign",[1]),("opposite",[2]),("small",[3]),
                          ("large",[4]),("perturb",[5,6])]:
            a=[evaluate(v,y,idx)for v in modes]
            group=[("all",np.arange(n))]
            if split=="dev":group.extend([("seen",np.flatnonzero(np.arange(n)%4<2)),("novel",np.flatnonzero(np.arange(n)%4>=2))])
            for subset,ix in group:
                for tag,(z,counts)in zip(TAGS,a):
                    estimates.append(dict(split=split,part=subset,window=scope,mode=tag,n=len(ix),**dict(zip(METRICS,z[ix].mean(0))),
                        **dict(zip(("miss","rise","false","other"),counts[ix].sum(0)))))
            if split=="dev" and scope in ("all","small","actual_sign"):
                w=rho.multinomial(n,np.full(n,1./n),size=12000)/n
                for k,(z,_)in zip(TAGS,a):
                    if k=="tangent":continue
                    delta=a[1][0]-z;lo,hi=np.quantile(w@delta,[.025,.975],axis=0)
                    for j,t in enumerate(METRICS):
                        contrasts.append(dict(window=scope,reference=k,metric=t,n=n,delta=delta[:,j].mean(),
                            lower=lo[j],upper=hi[j],fewer=int((delta[:,j]<0.).sum()),more=int((delta[:,j]>0.).sum())))
    export(out/"forecast.csv",estimates);export(out/"pairs.csv",contrasts)
    result(dict(groups=len(estimates),comparisons=len(contrasts),dev=72,cal=96,measures=METRICS))
def plan():
    f=receipt("zlfit")+receipt("zldata")+FL
    jobs={k:Task("mx_zlgrade.py",(k,),files=f,gpu=5000)for k in MODES}
    jobs["grade"]=Task("mx_zlgrade.py",("grade",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="grade":score(out)
    else:infer(k,out)
