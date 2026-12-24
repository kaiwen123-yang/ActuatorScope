"""Visible-history adapter for the frozen T grey box. CUDA midpoint, independent of RK4."""
import ctypes as ct
import hashlib
import os
import subprocess
import fcntl
import time
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch as t
from scipy.stats import qmc

from base37 import D, RUN, SCALE, save, sha, sign, get, load, write
from draw37 import basic_paths
from fit37 import path as fitted
import p1t_coordinates as chart
import p1t_evidence as evidence

# Preserve block update and coordinate transport exactly, but expose a variable
# number of blocks and the actual final eight physical continuations.
SRC = chart.SRC.split('__global__ void counterfactual')[0]
SRC = SRC.replace('filter(int n,','filter(int n,int blocks,')
SRC = SRC.replace('row*160','row*(48+8*blocks)').replace('row*480','row*(48+8*blocks)*3')
SRC = SRC.replace('j<14;', 'j<blocks;').replace('row*14','row*blocks').replace('row*112','row*blocks*8')
SRC = SRC.replace('if(j==3||j==7||j==13){','if(j+1==blocks){')
SRC = SRC.replace('int stop=j==3?0:(j==7?1:2),at=(row*3+stop)*8+g;', 'int at=row*8+g;')
assert 'row*14' not in SRC and 'stop=' not in SRC and 'row*112' not in SRC
SRC += r"""
extern "C" int observe37(int n,int blocks,const M* p,const float *u,const float *rx,
 const float *design,float *prior,float *replay,float *cost,float *param,X *state,
 M *model,float *taps,cudaStream_t stream){
 filter<<<n,256,0,stream>>>(n,blocks,p,u,rx,design,prior,replay,cost,param,state,model,taps);
 return int(cudaGetLastError());
}
__global__ void simulate37(int n,int a,int h,int separate,const X* xs,const M* ms,
 const float *last,const float *cmd,float *out,X *end){
 int id=blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=n*a*8)return;
 int i=id/(a*8),g=id%8,slot=id/8;
 X x=xs[i*8+g];M p=ms[i*8+g];
 float b=last[(i*2)*8+g],c=last[(i*2+1)*8+g];
 for(int j=0;j<h;j++){
    int index=slot*h+j;
    float u=cmd[separate?index*8+g:index];
    x=advance(p,x,b,c,u,4);
    project(p,x,c,u,out+(index*8+g)*6);
    b=c;c=u;
 }
 end[id]=x;
}
extern "C" int roll37(int n,int a,int h,int separate,const X* xs,const M* ms,
 const float *last,const float* cmd,float *out,X *end,cudaStream_t stream){
 simulate37<<<(n*a*8+127)/128,128,0,stream>>>(n,a,h,separate,xs,ms,last,cmd,out,end);
 return int(cudaGetLastError());
}
"""


@lru_cache(None)
def cuda():
    arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
    name=hashlib.sha256((SRC+arch).encode()).hexdigest()[:20]
    f=D/'tmp'/('bank_'+name+'.so')
    with (D/'tmp'/'cuda.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not f.exists():
            tmp=f.with_suffix('.part')
            src=f.with_suffix('.cu')
            src.write_text(SRC)
            subprocess.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,
                            '--fmad=false','-Xcompiler','-fPIC','-std=c++17','-O3','-shared',
                            str(src),'-o',str(tmp)],check=True)
            tmp.replace(f)
    lib=ct.CDLL(str(f))
    for fun,ni,npointer in [(lib.observe37,2,11),(lib.roll37,4,6)]:
        fun.argtypes=[ct.c_int]*ni+[ct.c_void_p]*(npointer+1)
        fun.restype=ct.c_int
    return lib


def tensor(a):
    return t.as_tensor(np.ascontiguousarray(a,dtype='f'),device='cuda')


def call(fun,ints,args):
    if not all(v.is_cuda and v.is_contiguous() and v.dtype==t.float32 for v in args):
        raise ValueError('CUDA contiguous FP32 inputs required')
    err=fun(*ints,*[v.data_ptr() for v in args],t.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError('CUDA return code '+str(err))


def roll(state,models,delay,plans):
    """(N, proposals, steps[,8]), each model uses only its own previous commands."""
    n,a,h=plans.shape[:3]
    individual=plans.ndim==4
    assert models.shape==(n,8,14) and state.shape==(n,8,8) and delay.shape==(n,2,8)
    assert plans.ndim==3 or (individual and plans.shape[3]==8)
    wave=t.empty((n,a,h,8,6),device=state.device)
    terminal=t.empty((n,a,8,8),device=state.device)
    call(cuda().roll37,[n,a,h,int(individual)],
         [state.contiguous(),models.contiguous(),delay.contiguous(),plans.contiguous(),wave,terminal])
    return wave,terminal


@t.no_grad()
def observe(cal,commands,rx):
    n,L=commands.shape
    blocks,tail=divmod(L-48,8)
    if blocks<1 or rx.shape!=(n,L,3):
        raise ValueError((commands.shape,rx.shape))
    end=48+blocks*8
    make=lambda *s:t.empty((n,*s),device='cuda')
    prior=make(8*blocks,8,6)
    replay=make(blocks,8,8,3)
    cost=make(blocks,8,2)
    meta=make(blocks,8,7)
    xs=make(8,8)
    ms=make(8,14)
    taps=make(blocks,8,8)
    draws=qmc.Sobol(d=8,scramble=True,seed=63).random_base2(m=16)
    design=tensor(draws[:blocks*256]*2-1)
    assert len(design)==blocks*256
    call(cuda().observe37,[n,blocks],
         [tensor(cal['param']),tensor(commands[:,:end]),tensor(rx[:,:end]),design,
          prior,replay,cost,meta,xs,ms,taps])
    if tail:
        initial=tensor(commands[:,end-2:end])[:,:,None].expand(-1,-1,8)
        ticks,terminal=roll(xs,ms,initial,tensor(commands[:,None,end:]))
        xs=terminal[:,0]
        prior=t.cat([prior,ticks[:,0]],1)
    delay=tensor(commands[:,-2:])[:,:,None].expand(-1,-1,8)
    support=evidence.evidence(rx[:,48:end].astype('f').reshape(n,blocks,8,3),
                              replay.cpu().numpy(),meta.cpu().numpy(),cost.cpu().numpy(),cal['param'])
    chart_scale=np.array([.08,3.,.08,3.]*2,'f')
    context=np.column_stack((2*cal['normalized']-1.,np.log1p(cal['residual']),np.log1p(cal['score'])))
    hist=np.concatenate([commands[:,48:,None]/.08,(prior.cpu().numpy()/SCALE).reshape(n,L-48,48)],-1)
    values=dict(context=context,coast=hist.astype('f'),rx=rx[:,48:].astype('f')/SCALE[:3],
                evidence=support,taps=taps.cpu().numpy()/chart_scale,
                xs=xs.cpu().numpy(),ms=ms.cpu().numpy(),delay=delay.cpu().numpy())
    assert all(np.isfinite(x).all()for x in values.values())
    return values


def branch(x,plans):
    wave,_=roll(tensor(x['xs']),tensor(x['ms']),tensor(x['delay']),tensor(plans))
    return np.concatenate([plans[...,None].astype('f')/.08,
                     (wave.cpu().numpy()/SCALE).reshape(*plans.shape,48)],-1)


def checked(tag):
    a=basic_paths(tag)[0]
    f=fitted(tag)
    src=get(f.with_suffix('.json'))
    assert sha(f)==src['sha'] and sha(a)==src['visible']
    return load(f),load(a)


def audit_saved():
    # Compare the complete new bank to the original signed prefix and branch features.
    root=RUN/'p1t'
    sl=slice(0,64)
    def fetch(kind,name,keys):
        f=root/kind/(name+'.npz')
        assert sha(f)==get(f.with_suffix('.json'))['sha']
        return [z[sl]for z in load(f,*keys).values()]
    u,r,p=fetch('raw','pilot',['commands','rx','plans'])
    ref=fetch('features','pilot',['context','coast','received','supports','branch'])
    raw=load(root/'refine'/'pilot.npz')
    a={k:v[sl] for k,v in raw.items()}
    x=observe(a,u,r)
    arrays=[x[k] for k in ('context','coast','rx','evidence')]
    arrays.append(branch(x,p[:,2]))
    ref[-1]=ref[-1][:,2]
    diffs=[]
    for v,w in zip(arrays,ref):
        diffs.append(float(np.max(abs(v-w))))
        np.testing.assert_allclose(v,w,rtol=2e-5,atol=2e-5)
    altered=r.copy()
    altered[:,120:]+=3.
    z=observe(a,u,altered)
    np.testing.assert_array_equal(x['coast'][:,:72],z['coast'][:,:72])
    np.testing.assert_array_equal(x['evidence'][:,:9],z['evidence'][:,:9])
    y=observe(a,u[:,:157],r[:,:157])
    appended=branch(y,u[:,None,157:160])
    np.testing.assert_allclose(x['coast'][:,109:],appended[:,0],rtol=3e-6,atol=3e-6)
    alt=p[:,2].copy()
    alt[:,:,6:]*=-1.
    np.testing.assert_array_equal(arrays[-1][:,:,:6],branch(x,alt)[:,:,:6])
    return dict(histories=len(u),max_diff=diffs,isolated=True,tail_replay=True)


def audit():
    cal,visible=checked('pilot')
    a={k:v[:64] for k,v in cal.items()}
    obs={k:v[:64] for k,v in visible.items()}
    u,r=obs['commands'],obs['rx']
    p=np.repeat(obs['plans'][:,None],3,1)
    raw=chart.a.run(a['param'],u,r,p)
    ref=evidence.construct(dict(commands=u,rx=r,plans=p),a,raw)
    x=observe(a,u,r)
    diffs={}
    for name,y,z in [('prefix',x['coast'],ref['coast']),('rx',x['rx'],ref['received']),
                     ('evidence',x['evidence'],ref['supports']),
                     ('future',branch(x,p[:,2]),ref['branch'][:,2]),
                     ('coordinates',x['taps'],chart.run(a['param'],u,r,p,raw))]:
        diffs[name]=float(abs(y-z).max())
        np.testing.assert_allclose(y,z,rtol=2e-5,atol=2e-5)
    alt=r.copy()
    alt[:,120:]*=-2.
    b=observe(a,u,alt)
    np.testing.assert_array_equal(x['coast'][:,:72],b['coast'][:,:72])
    np.testing.assert_array_equal(x['evidence'][:,:9],b['evidence'][:,:9])
    y=observe(a,u[:,:157],r[:,:157])
    tail=branch(y,u[:,None,157:160])
    np.testing.assert_allclose(x['coast'][:,109:],tail[:,0],rtol=3e-6,atol=3e-6)
    return dict(histories=len(u),max_diff=diffs,isolated=True,tail_replay=True)


def path(tag):
    return D/'p1'/(tag+'.bank.npz')


def version():
    return sign(__file__,chart.__file__,chart.a.__file__,chart.M.__file__,evidence.__file__)


def prepare(tag):
    start=time.perf_counter()
    f=path(tag)
    meta=f.with_suffix('.json')
    fitfile=fitted(tag)
    if meta.exists():
        old=get(meta)
        assert old['sha']==sha(f) and old['source']==version() and old['fit']==sha(fitfile)
        return
    cal,visible=checked(tag)
    x=observe(cal,visible['commands'],visible['rx'])
    x['plans']=branch(x,visible['plans'])
    if tag in ('future','acquire_future'):
        for a in x.values():
            np.testing.assert_array_equal(a[::2],a[1::2])
    save(f,**x)
    write(meta,dict(sha=sha(f),fit=sha(fitfile),source=version(),rows=len(x['xs']),
                    visible=get(fitfile.with_suffix('.json'))['visible'],
                    elapsed=time.perf_counter()-start))
    print('bank',tag,round(time.perf_counter()-start,2),time.strftime('%T'),flush=True)


if __name__=='__main__':
    t.set_num_threads(1)
    if sys.argv[1]=='saved':
        print(audit_saved())
    elif sys.argv[1]=='audit':
        result=audit()
        write(D/'results'/'bank_test.json',result)
        print(result)
    else:
        for k in sys.argv[1:]:
            prepare(k)
