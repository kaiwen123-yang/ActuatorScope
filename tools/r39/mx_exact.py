"""Exact Bayesian lower envelope for MX2's two-law single-axis problem, no Monte Carlo labels."""
import os,sys,csv,json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from mx_axis import expectation
from mx_flow import DIR,verify,verify_graph,result,dep,Task
from base39 import export

def expected(gap,loss,allowed):
    """Compute the action regions in log likelihood-ratio coordinates.

    Arm 1 beats alternative 2 iff A1-A2 + exp(logodds)*(B1-B2) <= 0.
    The conditional probabilities have a closed form even with nonuniform cut widths.
    """
    A,B=loss[:,0],loss[:,1]
    n,p,k=A.shape
    assert gap.shape==(n,p) and allowed.shape==A.shape
    da=A[..., :,None]-A[...,None,:]
    db=B[..., :,None]-B[...,None,:]
    against=allowed[...,None,:]
    tied=(da==0)&(db==0)&(np.arange(k)[:,None]>np.arange(k)[None,:])
    dominated=against&(((da>=0)&(db>=0)&((da>0)|(db>0)))|tied)
    with np.errstate(divide="ignore",invalid="ignore"):
        cut=np.log(abs(da))-np.log(abs(db))
    lo=np.where(against&(da>0)&(db<0),cut,-np.inf).max(-1)
    hi=np.where(against&(da<0)&(db>0),cut,np.inf).min(-1)
    keep=allowed&~dominated.any(-1)&(lo<hi)
    common=(A+B)*.5
    blind=np.where(allowed,common,np.inf).min(-1)
    zero=gap<=1.e-12
    d=np.where(zero,1.,gap)[...,None]
    pA=np.where(keep,ndtr(hi/d+.5*d)-ndtr(lo/d+.5*d),0.)
    pB=np.where(keep,ndtr(hi/d-.5*d)-ndtr(lo/d-.5*d),0.)
    valid=allowed.any(-1)
    err=max(abs(pA.sum(-1)-valid).max(),abs(pB.sum(-1)-valid).max())
    assert err<1.e-10,err
    res=np.where(zero,blind,.5*(pA*A+pB*B).sum(-1))
    res=np.where(valid,res,np.inf)
    oracle=.5*(np.where(allowed,A,np.inf).min(-1)+np.where(allowed,B,np.inf).min(-1))
    assert (res<=blind+1.e-10).all() and (res+1.e-10>=oracle).all()
    return res,float(err)

def unit():
    # Opposite costs, equal costs and one invalid alternative.
    g=np.array([[0.,.5,1.,3.,50.]])
    a=np.zeros((1,2,5,3))
    a[:,0]=[1.,0.,1.];a[:,1]=[0.,1.,0.]
    mask=np.ones_like(a[:,0],bool)
    z,_=expected(g,a,mask)
    np.testing.assert_allclose(z,ndtr(-.5*g),atol=1.e-12)
    mask[:,:,1]=False
    np.testing.assert_allclose(expected(g,a,mask)[0],.5,atol=1.e-12)
    mask[:]=False
    assert np.isinf(expected(g,a,mask)[0]).all()

def batch(i,out):
    unit()
    path=verify(DIR/"wave"/f"axis_{i:02}")
    with np.load(path/"mechanisms.npz")as d:
        x=d["prefix"];loss=d["loss"];rms=d["rms"];peak=d["peak"]
    n=len(x);idx=np.arange(n)
    avg=loss.mean(1);direct=avg.min(2).argmin(1)
    suffix=avg[idx,direct].argmin(1)
    ref=lambda v:v[idx,:,direct,suffix]
    burden=(rms<=ref(rms)[:,:,None,None]+1.e-7)&(peak<=ref(peak)[:,:,None,None]+1.e-7)
    masks={"track":np.ones_like(avg,bool),"effort":burden.all(1),
           "both":(burden&(loss<=ref(loss)[:,:,None,None]+1.e-7)).all(1)}
    for m in masks.values():assert m[idx,direct,suffix].all()
    outputs={};maximum=0.
    for noise in (1,4):
        norm=(x[:,1]-x[:,0])/np.array([.0015,.032])/noise
        last={}
        for packets in range(5):
            gap=np.sqrt(np.sum(norm[:,:,:packets]**2,axis=(2,3)))
            quad=expectation(gap,loss)
            for label,mask in masks.items():
                risk,err=expected(gap,loss,mask)
                maximum=max(maximum,err)
                if label in last:assert (risk<=last[label]+1.e-9).all()
                last[label]=risk
                choose=np.argmin(risk,axis=1)
                benefit=risk[idx,direct]-risk[idx,choose]
                oracle=np.where(mask[:,None],loss,np.inf).min(-1).mean(1)
                forced=oracle.min(-1)
                record=np.stack([risk[idx,direct],risk[idx,choose],benefit,forced,
                    choose!=direct,benefit>1.e-7,mask.any(-1).sum(-1),
                    abs(risk-quad).max(-1) if label=="track" else np.zeros(n),
                    (choose!=quad.argmin(-1)) if label=="track" else np.zeros(n),
                    (risk[idx,quad.argmin(-1)]-risk[idx,choose]) if label=="track" else np.zeros(n)],1)
                assert np.isfinite(record).all()
                outputs[f"{label}_{noise}_{packets}"]=record
    np.savez(out/"risk.npz",**outputs)
    result(dict(n=n,group=i,max_mass_error=maximum))

def close(out):
    parts=[];err=[]
    for i in range(16):
        folder=dep(f"b{i}")
        with np.load(folder/"risk.npz")as f:parts.append(dict(f))
        err.append(json.loads((folder/"result.json").read_text())["max_mass_error"])
    rows=[]
    for k in parts[0]:
        mode,noise,count=k.split("_")
        a=np.concatenate([p[k]for p in parts])
        assert len(a)==4096
        if count=="0":assert np.max(abs(a[:,2]))<1.e-9
        rows.append(dict(mode=mode,noise=noise,packets=count,n=len(a),direct=a[:,0].mean(),
                    active=a[:,1].mean(),extra=a[:,2].mean(),oracle=a[:,3].mean(),
                    changed=int(a[:,4].sum()),improved=int(a[:,5].sum()),prefixes=a[:,6].mean(),
                    GH_error=a[:,7].max() if mode=="track" else "",
                    GH_change=int(a[:,8].sum()) if mode=="track" else "",
                    GH_regret=a[:,9].mean() if mode=="track" else ""))
    export(out/"risk.csv",rows)
    result(dict(parents=4096,groups=16,rows=len(rows),max_mass_error=max(err)))

def plan():
    files=("mx_axis.py","base39.py",DIR/"wave/summary/done.json")
    verify_graph("wave",True)
    jobs={f"b{i}":Task("mx_exact.py",(i,),files=files)for i in range(16)}
    jobs["summary"]=Task("mx_exact.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:batch(int(sys.argv[1]),out)
