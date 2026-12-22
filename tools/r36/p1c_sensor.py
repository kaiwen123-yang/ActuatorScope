"""Frozen P1 sensor-path sensitivity; no new fitting and no private measurements."""
from pathlib import Path
import os, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import p1_data as a,p1b_data as b,p1_score as s

H=b.FOLDER
VIEWS=('exact','phase','noise','median','missed','last12')
def angular(ctx,key):
    """An independent 50 Hz clock samples a three-segment prescribed angular prehistory.
    Only measured positions enter the stop update. Neither turning time nor true g is passed to it.
    """
    n=len(ctx);R=np.random.default_rng([401234,key])
    phase=R.uniform(0.,1.,(n,1,1))
    x1=a.paths(a.PRE)[:,1][None,:,None]
    x2=a.paths(a.PRE)[:,2][None,:,None]
    duration=(ctx[:,8,0,None,None].astype(float)*12+20).round()
    top=(ctx[:,8,1,None,None].astype(float)*12+20).round()
    orient=ctx[:,8,2,None,None]
    # Common padding after release is not a new time-dependent signal. Rest is latched at zero.
    t=np.arange(0,115,dtype=float)[None,None,:]+phase
    smooth=lambda x:x**3*(10+x*(-15+6*x))
    def ramp(start,dt):
        return smooth(((t-start)/dt).clip(0,1))
    q=x1*ramp(3,16)+(x2-x1)*ramp(19,duration)-x2*ramp(19+duration+top,16)
    rounded=lambda x:np.rint(x*10.)*.1
    clean=rounded(q*orient)*orient
    noisy=rounded(q*orient+R.normal(size=q.shape)*.035)*orient
    # Known release fixture at origin. The first sample also precedes the loading path.
    noisy[:,:,:2]=0.
    # Take the completed path up to the release and three static samples.
    idx=19+duration+top+16+3
    noisy=np.where(t<idx,noisy,0.)
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(noisy,((0,0),(0,0),(1,1)),mode='edge'),3,axis=2)
    filtered=np.median(windows,axis=-1)
    def recover(y):
        z=a.stops(y)
        return ((z[...,1]-z[...,0])/2).clip(0,1)
    exact=np.broadcast_to(a.PRE,(n,3))
    partial=np.maximum(clean,0.)
    return np.stack([exact,recover(clean),recover(noisy),recover(filtered),recover(partial),
                     recover(np.zeros_like(clean[:,:,-12:]))],-1)
def qcurve():
    return a.trajectory(a.JSET[:,None,None],a.GRID[None,:,None],a.ACTIONS[None,:])[...,0]
def push(w,observed,ids,table):
    # Barycentric integration of all 101 gamma atoms on the 201-node motion grid.
    n=len(ids);rows=np.arange(n)[:,None]
    out=[]
    for z in observed.T:
        pos=z[:,None]*a.GRID[None,::2]*200
        i=np.minimum(pos.astype(int),199);h=pos-i
        dest=np.zeros((n,201))
        np.add.at(dest,(rows,i),w*(1.-h))
        np.add.at(dest,(rows,i+1),w*h)
        pred=s.grouped(dest,ids,table)
        out.append(pred-pred[:,:1])
    return np.stack(out,1)
def verify_inputs(tag):
    import p1_physics as f
    d=b.get(tag)
    # Rebuild inverse features solely from the visible record on the first 128 parents.
    x=d['context'][:128].astype(float);o=d['obs'][:128,:8].astype(float)
    phase=np.rint(o[:,:,0]*3).astype(int)
    duration=np.round((x[:,:8,3]+1)*50)/50
    raw=o[:,:,2:].reshape(-1,8,10,3)*[2.,450.,1.]
    packets=np.rint(raw/a.QUANT)*a.QUANT
    sd=(1+np.round(o[:,:,1:2],4))*a.NOISE
    profile=a.calibrated(d['load'][:128],phase,duration,packets,sd)
    u=x[:,:,:3].copy();u[:,:,:2]=np.round(u[:,:,:2]*12)/12
    e,summary=a.describe(u,profile)
    ev=d['evidence'][:128]
    err=max(float(np.max(abs(ev[:,:8,:6]-e))),float(np.max(abs(ev[:,8,6:]-summary))))
    assert err<2.e-5,err
    return err
def score(tag):
    d=b.get(tag);n=len(d['load']);x=d['context']
    obs=angular(x,b.ROOTS[tag][0]);assert obs.shape==(n,3,6)
    np.testing.assert_array_equal(obs[:,:,-1],0.)
    truth=d['truth'][...,0].astype(float)
    truth=truth-truth[:,:,:1]
    table=qcurve()
    bank=a.tables()[0][:,::2]
    out={};curves={}
    for k in ['physical','signed','plain','gru','small']:
        paths=[b.prior(tag)] if k=='physical' else []
        if not paths:
            for seed in a.SEEDS:
                with np.load(H/'pred_v2'/f'{tag}_{k}_{seed}.npz',allow_pickle=False) as v:
                    assert v['sig'][0]==a.hashfile(H/'models'/f'{k}_{seed}.pt')
                    assert v['sig'][1]==a.hashfile(H/'data'/('prior_'+tag+'.npz'))
                    paths.append(v['weights'])
        per=[]
        for w in paths:
            w=w.astype(float);w/=w.sum(1,keepdims=True)
            old=s.grouped(w,d['load'],bank)[...,0];old=old-old[:,:,:1]
            pred=push(w,obs[:,:,0],d['load'],table)
            np.testing.assert_allclose(old,pred,atol=2.e-7,rtol=0)
            row={}
            for m,v in enumerate(VIEWS):
                q=pred if m==0 else push(w,obs[:,:,m],d['load'],table)
                row[v]=s.rms((q-truth)[:,1:,1:])*s.UNIT
            per.append(row)
        out[k]={v:float(np.stack([z[v] for z in per]).mean()) for v in VIEWS}
        curves[k]=np.mean([z['exact'] for z in per],0)
    with np.load(H/'reports'/f'pairs_{tag}.npz',allow_pickle=False)as yy:
        for k,val in curves.items():np.testing.assert_allclose(yy[k],val,atol=2.e-7,rtol=0)
    return tag,dict(paths=out,feature_error=verify_inputs(tag),n=n,
           error_g0=dict(zip(VIEWS,abs(obs-obs[:,:,:1]).mean((0,1)).tolist())))
if __name__=='__main__':
    a.co.verify()
    print('checking tables and replay',flush=True)
    with ProcessPoolExecutor(4)as pool:
        results=dict(pool.map(score,b.ROOTS))
    report=dict(version='AS-R36P1C',scope='development path sensitivity only',hardware=False,sealed=False,
          sources=[*b.src(),a.hashfile(s.__file__),a.hashfile(__file__),a.hashfile(H/'reports'/'results.json')],
          by_root=results)
    a.safe_json(H/'reports'/'sensor.json',report)
    print('PASS',[(tag,v['paths']['signed']) for tag,v in results.items()])
