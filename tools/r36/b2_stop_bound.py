"""Mechanism diagnosis: how much can a perfectly informed stopping rule recover?"""
from common import *
import b2_valuebase as v,b2_plant as b,b2_reprice as fine
import sys
def evaluate_set(y,eligible,prior,baseline):
    # Reprice an alternative override at any time on the original controller path.
    d=y-baseline[:,None,None]
    valid=(d[...,1:]<=1.e-10).all(-1)&eligible
    saved=np.where(valid,-d[...,0],0.).clip(min=0)
    best=saved.max((1,2))
    already=prior//5
    t=np.arange(12)[None,:,None]
    def compare(mask):
        gain=np.where(mask,saved,0.).max((1,2))
        return [float(gain.mean()),int((gain>1.e-7).sum()),int((gain>.1).sum())]
    return dict(same=compare(t==already[:,None,None]),earlier=compare(t<already[:,None,None]),
                later=compare(t>already[:,None,None]),all=compare(True),by_case=best.reshape(-1,6).mean(0).tolist())
def conduct(tag):
    initial,cost,idx,open1,worlds,flags=v.gather(tag)
    y=v.centered(cost,idx)
    q=v.candidates(worlds,idx)
    a=v.policy(q["robust"])
    d0=v.realized(y,a)
    same=(np.arange(5)[None,None,:]==idx[:,:,None])
    witnesses=(worlds-worlds[np.arange(len(idx))[:,None,None],np.arange(12)[None,:,None],np.arange(9)[None,None],idx[:,:,None]][:,:,:,None])
    supported=(witnesses[...,1:]<=1.e-8).all(-1)&(witnesses[...,0]<-1.e-6)
    robust=(q["robust"][...,1:]<=1.e-8).all(-1)&(q["robust"][...,0]<-1.e-6)
    out={}
    for key,ok in [('any',~same),('some',supported.any(2)),('all',robust)]:
        out[key]=evaluate_set(y,ok,a,d0)
    ref=[]
    for i in range(0,b.SPLITS[tag][1],32):
        with np.load(fine.path(tag,i)) as f:
            ref.append(f["outcomes"][...,v.IDX]-f["baseline"][:,v.IDX][:,None,None,:])
    dense=v.realized(np.concatenate(ref),a)
    report("b2_timing_limit_"+tag,inspection=out,root=b.SPLITS[tag][0],parents=len(idx)//6,
           delta8=dense.mean(0).tolist(),delta4=d0.mean(0).tolist(),max_error=np.abs(dense-d0).max(0).tolist(),
           signature=sha(Path(__file__)))
    print(tag,out,flush=True)
if __name__=="__main__":
    verify()
    for tag in ("dev","cal"):conduct(tag)
