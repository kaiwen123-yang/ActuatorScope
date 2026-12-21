"""Hypothesis selection based on history mass and fixed action contrasts only."""
import numpy as np
from p29_bank import lib,pool,virtual


def proposals(x,b,rx,p,extra):
    n=len(p)
    u=np.ascontiguousarray(rx,dtype=float)
    more=[]
    for scale in (.8,1.25):
        q=extra.copy()
        q[...,4]=np.clip(q[...,4]*scale,.002,.012)
        q[...,15]=np.clip(q[...,15]/scale,.4,1.9)
        more.append(q)
    cand=np.ascontiguousarray(np.concatenate([p,pool(extra),*more],1),dtype=float)
    assert cand.shape==(n,32,16)
    err=np.empty((n,32,5));temp=np.empty((n,32,25))
    lib(b)(n,32,*(a.ctypes.data for a in (u,cand,err,temp)))
    contrast,cost=virtual(x,u,cand)
    assert np.isfinite(contrast).all() and np.isfinite(cost).all() and np.isfinite(err).all()
    # Change of ranking under common virtual actions; compare every pair of the five.
    j,k=np.triu_indices(5,1)
    rank=np.tanh((cost[:,:,j]-cost[:,:,k])/1.5)
    div=np.sqrt(np.mean((contrast[:,:,None]-contrast[:,None])**2,-1))
    dis=np.mean(np.abs(rank[:,:,None]-rank[:,None]),-1)
    energy=np.log1p(err[:,:,0])
    same=np.all(cand[:,:,None]==cand[:,None,:],axis=3)
    ans={}
    # Soft history mass splits between exact duplicate proposals.
    mass=np.exp(-6.*(energy-energy.min(1,keepdims=True)))/same.sum(2)
    mass/=mass.sum(1,keepdims=True)
    dist=.095*np.log1p(div/1.5)+.16*dis
    # Explicit ordering disagreements supplement smoothed differences.
    dist+=.10*np.mean((rank[:,None]*rank[:,:,None])<-.05,axis=3)
    for name in ("fit","impact","cover"):
        rows=np.arange(n)[:,None]
        sel=np.tile(np.arange(4),(n,1))
        s=energy.copy()
        s[:,:4]=np.inf
        for pos in range(4):
            # Both policies get identical 32 proposals and the same admissibility gate.
            novel=~same[rows,sel].any(1)
            ok=novel & (s<=s.min(1,keepdims=True)+.22)
            ok=np.where(ok.any(1,keepdims=True),ok,s==s.min(1,keepdims=True))
            distance=(.095*np.log1p(div/1.5)+.16*dis)[rows,sel].min(1)
            priority=s-distance if name=="impact" and pos else s
            if name=="cover" and pos:
                nearest=dist[rows,sel].min(1)
                # Expected decrease of the nearest selected representative distance.
                gain=(np.maximum(nearest[:,None]-dist,0.)*mass[:,None]).sum(2)
                priority=.15*(s-s.min(1,keepdims=True))-gain
            ix=np.where(ok,priority,np.inf).argmin(1)
            assert np.all(ix>=4)
            s[np.arange(n),ix]=np.inf
            sel=np.column_stack([sel,ix])
        chosen=sel[:,4:]
        bank=cand[rows,chosen]
        index=np.arange(n)[:,None,None]
        selected=dis[index,sel[:,:,None],sel[:,None,:]]
        diag=np.column_stack([energy[rows,chosen].mean(1),(chosen>=24).mean(1),
                        ((chosen>=8)&(chosen<24)).mean(1),selected.mean((1,2)),(dist[rows,sel].min(1)*mass).sum(1)])
        ans.update({name+"_extra":bank,name+"_errors":err[rows,sel],name+"_index":chosen,name+"_diag":diag})
    return ans
