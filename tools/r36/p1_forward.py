"""Synthetic P1-only prediction from completed 50 Hz calibration evidence.
No ground-truth or future readings are accepted. No hardware interface."""
import numpy as np
import time
import torch as t
import p1_data as a,p1_physics as phys,p1_net as old,p1b_net as net
from functools import lru_cache

VISIBLE={'J','ticks','directions','hold','phase','sigma','packets'}
def observed(ctx,obs):
    """Invert the stored lossless scaling on the physical record, not its model features."""
    si=ctx[...,:3].astype(float)
    phase=np.rint(obs[:,:8,0]*3).astype(int)
    y=obs[:,:8,2:].reshape(-1,8,10,3)*[2.,450.,1.]
    return dict(J=(ctx[:,8,4].astype(float)*.004+.016).round(6),
        ticks=np.rint(si[...,:2]*12+20).astype(int),directions=si[...,2],
        hold=np.rint((ctx[:,:,3].astype(float)+1)*50).astype(int),
        phase=phase,sigma=(1+np.round(obs[:,:8,1:2].astype(float),4))*a.NOISE,
        packets=np.rint(y/a.QUANT)*a.QUANT*si[:,:8,2,None,None])
def encode(h):
    assert h.keys()==VISIBLE
    n=len(h['J'])
    for k,sh in dict(J=(),ticks=(9,2),directions=(9,),hold=(9,),phase=(8,),sigma=(8,3),packets=(8,10,3)).items():
        assert h[k].shape==(n,*sh) and np.isfinite(h[k]).all(),k
    assert np.isin(h['directions'],[-1,1]).all() and (h['hold']>0).all()
    assert (h['sigma']>0).all() and np.isin(h['phase'],np.arange(4)).all()
    j=np.abs(h['J'][:,None]-a.JSET).argmin(1)
    np.testing.assert_allclose(a.JSET[j],h['J'],atol=1.e-8)
    coords=np.concatenate([(h['ticks']-20)/12,h['directions'][...,None]],2)
    d=.02*h['hold']
    packet=h['packets']*h['directions'][:,:8,None,None]
    prof=a.calibrated(j,h['phase'],d[:,:8],packet,h['sigma'])
    info,summary=a.describe(coords,prof)
    obs=np.zeros((n,9,32),np.float32)
    obs[:,:8,:2]=np.stack([a.PHASE[h['phase']]/.015,h['sigma'][...,0]/a.NOISE[0]-1],2)
    obs[:,:8,2:]=(packet/[2.,450.,1.]).reshape(n,8,30)
    ev=np.zeros((n,9,10),np.float32);ev[:,:8,:6]=info;ev[:,8,6:]=summary
    ctx=np.concatenate([coords,(d-1)[...,None],np.broadcast_to((h['J']-.016)[:,None,None]/.004,(n,9,1))],2).astype('f')
    pr=phys.physical(ctx,prof.astype('f'),ev)['model_avg']
    return old.select(dict(context=ctx,obs=obs,evidence=ev)),pr.astype('f'),j
@lru_cache(12)
def model(kind,seed,device):return net.load(kind,seed,device)[0]
@t.inference_mode()
def infer(h,kind='physical',seed=4111,device='cuda'):
    x,prior,j=encode(h)
    if kind=='physical':return prior,j
    w=t.as_tensor(prior,device=device)
    q=model(kind,seed,device)(t.as_tensor(x,device=device),w,net.features(w))
    return q.cpu().numpy(),j

def forecast(weights,j,surviving_preload,reference_deg,direction):
    """One cold-start cut, known J, independently specified visible path and held action.
    surviving_preload is the initial magnitude *before* the unloaded dwell; weights propagate it.
    reference_deg is in the canonical positive direction. Time samples run from 20 to 200 ms.
    """
    assert len(weights)==101 and 0<=j<len(a.JSET) and 0<=surviving_preload<=1
    assert 0<=reference_deg<=6 and direction in (-1,1)
    assert min(weights)>=0 and abs(weights.sum()-1)<2.e-6
    w=weights.astype(float)/weights.sum()
    worlds=direction*a.trajectory(a.JSET[j],a.GRID[::2]*surviving_preload,float(reference_deg))
    mean=np.einsum('w,wtc->tc',w,worlds)
    # Sorting per channel also handles nonmonotone speed responses.
    order=np.argsort(worlds,axis=0);cdf=w[order].cumsum(0)
    sort=np.take_along_axis(worlds,order,axis=0)
    bounds=np.stack([np.take_along_axis(sort,(cdf<level).sum(0)[None,...],axis=0)[0]for level in (.05,.95)])
    return dict(mean=mean,limits=bounds,worlds=worlds,weights=w)
def deterministic_check():
    raw=a.read('pilot');h=observed(raw['context'],raw['obs'])
    x,pr,j=encode(h)
    np.testing.assert_allclose(x,old.select(raw),atol=1.e-6)
    np.testing.assert_array_equal(j,raw['load'])
    np.testing.assert_allclose(pr,phys.physical(raw['context'],raw['profile'],raw['evidence'])['model_avg'],atol=2.e-6)
    try:encode(dict(h,truth=0))
    except AssertionError:pass
    else:raise ValueError('invalid channel')
    p=forecast(pr[0],j[0],1.,5.,1)
    v=forecast(pr[0],j[0],1.,1.5,1)
    z=forecast(pr[0],j[0],1.,5.,-1)
    np.testing.assert_array_equal(p['mean'],-z['mean'])
    np.testing.assert_allclose(v['worlds'].std(0),0.,atol=1.e-9)
    return float(np.abs(x-old.select(raw)).max())
if __name__=='__main__':print('inference parity',deterministic_check())
