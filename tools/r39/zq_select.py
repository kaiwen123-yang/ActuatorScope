"""Causal choice from nonlinear-screened candidates using the learned differential distribution."""
import numpy as np
from mx_zqrisk import FILES,KINDS,SEEDS,tag,DIR,ensemble,predict
from zq_value import feature_batch
from mx_flow import verify
RF=FILES+("zq_select.py",)+tuple(DIR/"zqrisk"/tag(k,j)/"done.json" for k in KINDS for j in SEEDS)
RULES=("rank","tail","guard","value","small","short","pose","path","equal","limit","physics_rank","hold")
def options(d):
    # Never let the training-only overshoot or a training-only fallback enter a policy.
    legal=d["valid"].reshape(-1,d["valid"].shape[-1])[:,:10].copy()
    passed=d["score"].reshape(-1,d["score"].shape[-1])[:,:3]>0.
    legal[:,1:]=legal[:,1:]&np.tile(passed,3)
    legal[:,0]=False
    return legal
def choose(d,f,z,rule="rank"):
    valid=options(d);n=len(valid)
    A=np.arange(10)[None,:]
    if rule=="hold":return np.zeros(n,dtype=int)
    if rule in ("equal","pose","path"):
        k={"equal":1,"pose":2,"path":3}[rule]
        return np.where(valid[:,k],k,0)
    base=z["label"][:,:10];r=z["rise"][:,:10,6:]
    peak=np.sort(r,axis=-1)[:,:,-3:].mean(2)
    gain=(-z["change"][:,:10,1]/.01).clip(-1.,1.)
    p=base[...,2];over=base[...,3];task=base[...,1]
    # A is an action slot, never a plant label. All coefficients are fixed before evaluation.
    utility=p+.04*task+.025*gain-.09*peak-.70*over
    if rule=="tail":utility=p+.03*gain-.16*peak-1.75*over
    if rule=="guard":valid&=(over<=.06)&(peak<=.52)
    if rule=="value":utility=.17*p+.34*gain+.08*task-.45*over
    if rule=="small":valid&=f["scale"][:,:10]<=.35001
    if rule=="short":valid&=(A>=4)&(A<=6)
    if rule=="limit":
        valid&=(A==7)
    if rule=="physics_rank":utility=-f["central"][:,:10,1]
    assert rule in RULES
    assert np.isfinite(utility).all()
    idx=np.where(valid,utility,-np.inf).argmax(1)
    return np.where(valid.any(1),idx,0)
def select(d,models,rule="rank",device="cpu"):
    f=feature_batch(d);z=predict(f,models,device)
    return choose(d,f,z,rule),f,z
