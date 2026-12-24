"""Causal partial physical refresh at a query, without changing a measurement or command.

The speculative last update is used only for the forecast attached to that query.
It does not count the same packets twice when the original full-block filter resumes.
"""
import ctypes as ct
import fcntl
import hashlib
import os
import subprocess
import sys
from functools import lru_cache

import numpy as np
import torch as t
from scipy.stats import qmc

from base37 import D,SCALE,sha,sign,get,load,save,write
import bank37 as bank
import cross37 as cross
import feedback37 as fb
from cross_eval37 import model,OLD
from table37 import csvfile
from comparison37 import contrast

ROOT=D/'cadence'
TYPES=(*cross.TYPES,'preload')
TIMES=(0,1,2,3,4,5,6,7,8,16)
PHASES=['normal','flush','frozen','fast']
# Normal: block filter. Flush: use all remaining packets once at forecast time.
# Frozen: no packet update since last complete block. Fast: neural packet update, no block update.
SOURCE=bank.SRC.split('extern "C" int observe37')[0]
SOURCE=SOURCE.replace('filter(int n,int blocks,','filter(int n,int blocks,int tail,')
SOURCE=SOURCE.replace('int cut=48+8*j;','int cut=48+8*j; int avail=(j+1==blocks?tail:8);')
assert SOURCE.count('for(int t=0;t<8;t++)')==2
SOURCE=SOURCE.replace('for(int t=0;t<8;t++)','for(int t=0;t<avail;t++)')
SOURCE=SOURCE.replace('cut+7-48','cut+avail-1-48').replace('u[cut+6],u[cut+7]','u[cut+avail-2],u[cut+avail-1]')
# Unavailable observations carry exactly zero weight. Keep 24 in the score to
# avoid boosting the relative support of a direction on one noisy observation.
SOURCE+=r"""
extern "C" int partial37(int n,int blocks,int tail,const M* p,const float *u,const float *rx,
 const float *design,float *prior,float *replay,float *cost,float *param,X *state,
 M *model,float *taps,cudaStream_t stream){
 filter<<<n,256,0,stream>>>(n,blocks,tail,p,u,rx,design,prior,replay,cost,param,state,model,taps);
 return int(cudaGetLastError());
}
"""


@lru_cache(None)
def code():
    arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
    key=hashlib.sha256((SOURCE+arch).encode()).hexdigest()[:16]
    f=D/'tmp'/('partial_'+key+'.so')
    with (D/'tmp'/'partial.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not f.exists():
            src=f.with_suffix('.cu')
            tmp=f.with_suffix('.part')
            src.write_text(SOURCE)
            subprocess.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false',
                            '-Xcompiler','-fPIC','-std=c++17','-O3','-shared',str(src),'-o',str(tmp)],check=True)
            tmp.replace(f)
    op=ct.CDLL(str(f)).partial37
    op.argtypes=[ct.c_int]*3+[ct.c_void_p]*12
    op.restype=ct.c_int
    return op


def partial(cal,commands,rx,padding=0.):
    n,L=commands.shape
    blocks=(L-48+7)//8
    end=48+8*blocks
    tail=L-end+8
    assert blocks>0 and 1<=tail<=8
    x=np.full((n,end),padding,'f')
    r=np.full((n,end,3),padding,'f')
    x[:,:L]=commands
    r[:,:L]=rx
    make=lambda *s:t.zeros((n,*s),device='cuda')
    prior=make(8*blocks,8,6)
    replay=make(blocks,8,8,3)
    cost=make(blocks,8,2)
    meta=make(blocks,8,7)
    xs=make(8,8)
    ms=make(8,14)
    taps=make(blocks,8,8)
    draws=qmc.Sobol(d=8,scramble=True,seed=63).random_base2(m=16)
    design=bank.tensor(draws[:blocks*256]*2-1)
    bank.call(code(),[n,blocks,tail],[bank.tensor(cal['param']),bank.tensor(x),bank.tensor(r),design,
                                      prior,replay,cost,meta,xs,ms,taps])
    r[:,L:]=0.
    support=bank.evidence.evidence(r[:,48:].reshape(n,blocks,8,3),replay.cpu().numpy(),
                                   meta.cpu().numpy(),cost.cpu().numpy(),cal['param'])
    coords=taps.cpu().numpy()/np.tile(np.array([.08,3.,.08,3.],'f'),2)
    return dict(xs=xs.cpu().numpy(),ms=ms.cpu().numpy(),e=support[:,-1],t=coords[:,-1],
                delay=np.repeat(x[:,L-2:L,None],8,2))


def features(cal,u,r,plans):
    # Always stop just before the last possibly incomplete block. Store the common
    # pre-update history and compare two reference choices at one locked physical time.
    tail=(u.shape[1]-49)%8+1
    h=bank.observe(cal,u[:,:-tail],r[:,:-tail])
    terminal=partial(cal,u,r)
    suffix=u[:,None,-tail:]
    seen=bank.branch(h,suffix)[:,0]
    wave,xs=bank.roll(bank.tensor(h['xs']),bank.tensor(h['ms']),bank.tensor(h['delay']),bank.tensor(suffix))
    prior=bank.branch(dict(xs=xs[:,0].cpu().numpy(),ms=h['ms'],delay=terminal['delay']),plans)
    after=bank.branch(terminal,plans)
    return dict(context=h['context'],coast=h['coast'],rx=h['rx'],evidence=h['evidence'],taps=h['taps'],
                seen=seen,sensor=r[:,-tail:].astype('f')/SCALE[:3],before=prior,after=after,
                last=terminal['e'],coords=terminal['t'])


def update(net,state,b):
    if net is None:
        return (b['last'][:,:,16],)
    if net.mode not in ('gru','gru37','direct37'):
        result=net.update(state,b['last'],b['coords'])
        return result if hasattr(net,'receive') else result[0]
    event=state[-2].clone()
    event[:,4:]=t.cat([b['last'].flatten(1),b['coords'].flatten(1)],1)
    return (*state[:-2],event,b['last'][:,:,16])


def advance(name,net,state,b,sensor):
    if net is None:
        return state
    for j in range(b['seen'].shape[1]):
        feature=b['seen'][:,j]
        if hasattr(net,'advance_worlds'):
            v=feature[:,:1]
            if net.separate:
                v=v.expand(-1,8)
            state,y=net.advance_worlds(state,v,feature[:,1:].unflatten(-1,(8,6)))
        else:
            state,y,_,_=net.autonomous(state,feature[:,None])
        if sensor:
            r=b['sensor'][:,j]
            if hasattr(net,'receive'):
                state=net.receive(state,r,y)
            elif net.mode=='gru' or net.mode=='gru37' or net.mode=='direct37':
                note=state[-2].clone()
                note[:,:3]=r
                note[:,3]=1.
                state=(*state[:-2],note,state[-1])
            else:
                state=net.observe(state,r,y[:,0])
    return state


@t.inference_mode()
def proposals(name,net,b):
    state=fb.history(net,b)
    fast=advance(name,net,state,b,True)
    frozen=advance(name,net,state,b,False)
    a=fb.open_wave(name,net,frozen,b['before'])
    c=fb.open_wave(name,net,fast,b['before'])
    d=fb.open_wave(name,net,update(net,fast,b),b['after'])
    return t.stack([d if b['seen'].size(1)==8 else c,d,a,c],1)


def condition(kind,k):
    return kind,92 if kind=='preload' else 60,40,k


def common():
    f=cross.ROOT/'common.npz'
    assert sha(f)==get(cross.ROOT/'common.json')['initial']
    c=load(f)
    return {k:v for k,v in c.items() if k not in ('commands','rx')}


def generate(kind):
    cal=common()
    inp={}
    for k in TIMES:
        spec=condition(kind,k)
        title=f'{kind}_{k}'
        u,r,p,y=cross.simulate(spec)
        b=features(cal,u,r,p)
        f=ROOT/(title+'.npz')
        if spec in cross.GRID:
            orig=load(cross.ROOT/(cross.name(spec)+'.target.npz'))['truth']
            np.testing.assert_array_equal(y,orig)
            source=load(cross.ROOT/(cross.name(spec)+'.bank.npz'),'plans')
            np.testing.assert_array_equal(b['after' if b['seen'].shape[1]==8 else 'before'],source['plans'])
        save(f,**b)
        g=ROOT/(title+'.truth.npz')
        save(g,y=y)
        inp[str(k)]=dict(bank=sha(f),truth=sha(g),tail=b['seen'].shape[1])
        print(kind,k,b['seen'].shape[1],flush=True)
    write(ROOT/(kind+'.json'),dict(rows=inp,source=sha(__file__)))


@t.inference_mode()
def pilot():
    cal={k:v[:32]for k,v in common().items()}
    models={m:model(m,5011 if m in OLD else 6101)for m in ('pooled','joint','equal','gru')}
    results=[]
    for k in (1,5):
        u,r,p,_=cross.simulate(condition('idle_load',k))
        u,r,p=u[:32],r[:32],p[:32]
        first=partial(cal,u,r)
        other=partial(cal,u,r,padding=-.055)
        for key in first:
            np.testing.assert_array_equal(first[key],other[key])
        orig=bank.observe(cal,u,r)
        orig['plans']=bank.branch(orig,p)
        b=fb.tensor_bank(features(cal,u,r,p))
        old=fb.tensor_bank(orig)
        for name,net in models.items():
            expected=fb.open_wave(name,net,fb.history(net,old),old['plans'])
            forecast=proposals(name,net,b)
            t.testing.assert_close(forecast[:,0],expected,atol=.0004,rtol=.0004)
            results.append(dict(name=name,packets=k,maximum=float((forecast[:,0]-expected).abs().max())))
    write(ROOT/'pilot.json',dict(check=results,unused_padding='identical'))
    print(results,flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    if sys.argv[1]=='pilot':
        pilot()
    else:
        generate(sys.argv[1])
