"""Causal B4 forecasts and physical, per-packet load envelopes. No simulation labels used."""
import os
import sys
import ctypes as ct
import hashlib
import fcntl
from functools import lru_cache
import subprocess
import torch as t
import numpy as np

from base37 import D,SCALE,get,sha,load,save,write,sign,SEEDS
import query_fit37 as fit
import fresh_predict37 as joint
import interval37 as physical
import mpc37 as ctrl
import bank37 as bank
import burden_data37 as data
from burden_data37 import ROOT,DEV,TEST,FIT

# Same time-grid, source shift and integrator as C6. Emit statistics per tick
# so the learned state cannot use a future maximum to change an earlier estimate.
SRC=physical.SRC
old="""      x=y;
    }
 }
 float *dest=out+thread*4;
 dest[0]=im;dest[1]=sqrtf(ii/count);dest[2]=sm;dest[3]=sqrtf(ss/count);"""
new="""      x=y;
    }
    if(tick>=rx && (tick+1-rx)%20==0) {
        float* dest=out+(thread*h+j)*4;
        dest[0]=im;dest[1]=sqrtf(ii/count);dest[2]=sm;dest[3]=sqrtf(ss/count);
        im=sm=ii=ss=0.f;count=0;
    }
 }"""
assert SRC.count(old)==1
SRC=SRC.replace(old,new)


@lru_cache(None)
def engine():
    arch='sm_'+''.join(map(str,t.cuda.get_device_capability()))
    token=hashlib.sha256((SRC+arch).encode()).hexdigest()[:16]
    so=D/'tmp'/('packet_'+token+'.so')
    with (D/'tmp'/'packet.lock').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not so.exists():
            cu=so.with_suffix('.cu')
            cu.write_text(SRC)
            part=so.with_suffix('.part')
            subprocess.run([os.getenv('NVCC','/usr/local/cuda/bin/nvcc'),'-arch='+arch,'--fmad=false',
                 '-Xcompiler','-fPIC','-std=c++17','-O3','-shared',str(cu),'-o',str(part)],check=True)
            part.replace(so)
    fn=ct.CDLL(str(so)).dense37
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*7
    fn.restype=ct.c_int
    return fn


def totals(z):
    peak=z[...,::2].amax(-2)
    energy=z[...,1::2].square().mean(-2).sqrt()
    return t.stack((peak,energy),-1).flatten(-2)


def grid(b,paths,check=False):
    n,k,g,h,c=paths.shape
    assert (g,c)==(16,7)
    xs=b['xs'].flatten(0,1)
    ms=b['ms'].flatten(0,1)
    delay=b['delay'].repeat_interleave(2,0)
    y=paths.unflatten(2,(2,8)).transpose(1,2).flatten(0,1)
    cmd=y[...,0].transpose(2,3).contiguous()
    nominal,_=bank.roll(xs,ms,delay,cmd)
    err=(y[...,5:7].transpose(2,3)-nominal[...,4:6]).contiguous()
    intervals=xs.new_empty(n*2,k,8,7,h,4)
    buffers=[v.contiguous()for v in [xs,ms,delay,cmd,err,intervals]]
    bank.call(engine(),[n*2,k,h,7,4],buffers)
    if check:
        original=physical.quadrature(xs,ms,delay,cmd,err,7,4)
        t.testing.assert_close(totals(intervals),original,rtol=4.e-6,atol=4.e-6)
    return intervals.unflatten(0,(n,2)).transpose(1,2).flatten(2,3)


def extract(b,paths,mass,check=False):
    z=grid(b,paths,check)
    n,k,g,h,c=paths.shape
    w=mass[:,None,:,None,None]
    moments=z.mean(3)
    # Seven discrete source offsets with the same endpoint clamping convention as C6.
    # Their spread is a feature, not a calibrated probability distribution.
    spread=z.amax(3)-z.amin(3)
    def describe(series):
        mean=(series*w).sum(2)
        std=((series-mean[:,:,None]).square()*w).sum(2).sqrt()
        return mean,std
    context=t.cat([b['packet'],b['delay'][:,1,:1],mass],1)
    features=t.cat([*describe(paths),*describe(moments),(spread*w).sum(2),
                    context[:,None,None].expand(n,k,h,-1)],-1)
    assert features.shape==(n,k,h,46)
    nominal=ctrl.candidate_scores(paths,mass,b['ref'][:,:h])[0]
    full=totals(z)
    phase=((full-full[:,:1]).amax(3)*mass[:,None,:,None]).sum(2)
    return dict(features=features,forecast=nominal,phase=phase)


def input_at(net,b):
    state,mass=net.assimilate(b)
    return state,mass.flatten(1)


def commands(net,state,b,held):
    params=data.law.config(data.HELD,'cuda')[None].expand(len(b['xs']),-1,-1)if held else None
    out=net.controlled(state,b,params).flatten(2,3)
    return out*out.new_tensor([.08,*SCALE])


@t.inference_mode()
def training(net,tag,seed):
    # Only support, cached history, forecast initialization, natural command and target.
    label=fit.train_fields(seed,tag,False)
    label['first']=label['first'][:,list(FIT)]
    items=[]
    for start in range(0,len(label['s']),128):
        b=fit.move({k:v[start:start+128]for k,v in label.items()})
        prior,mass=input_at(net,b)
        paths=commands(net,prior,b,False)
        z=extract(b,paths,mass,tag=='demo')
        if tag=='demo':
            alt={**b,'ref':b['ref'].clone()}
            alt['ref'][:,5:]*=-1.
            changes=commands(net,prior,alt,False)
            trial=extract(alt,changes,mass)
            t.testing.assert_close(z['features'][:,:,:5],trial['features'][:,:,:5],atol=0.,rtol=0.)
            assert (z['features'][:,:,5:]-trial['features'][:,:,5:]).abs().max()>.01
        items.append(z['features'].cpu().numpy())
    return dict(features=np.concatenate(items))


@t.inference_mode()
def evaluation(net,tag,seed):
    public=data.observed(tag)
    out={'pulse':[],'held':[]}
    for i in range(0,len(public['cmd']),128):
        ix=slice(i,i+128)
        obs=joint.Composed((net,None),public,ix)
        b=dict(packet=obs.packet,xs=obs.xs,ms=obs.ms,delay=obs.delay,
               ref=bank.tensor(public['ref'][ix]),first=bank.tensor(public['first'][ix]))
        for kind in out:
            paths=commands(net,obs.state,b,kind=='held')
            z=extract(b,paths,obs.mass.flatten(1))
            out[kind].append({k:v.cpu().numpy()for k,v in z.items()})
    return {group+'_'+k:np.concatenate([v[k]for v in rows])for group,rows in out.items()for k in rows[0]}


def file(seed,tag):
    return ROOT/'input'/f'{seed}_{tag}.npz'


def run(seed,tags):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    m=fit.acquire('full',seed)
    source=sign(__file__,fit.q.__file__,physical.__file__,bank.__file__,data.__file__)
    for tag in tags:
        f=file(seed,tag)
        fields=training(m,tag,seed)if tag in DEV else evaluation(m,tag,seed)
        assert all(np.isfinite(v).all()for v in fields.values())
        save(f,**fields)
        write(f.with_suffix('.json'),dict(sha=sha(f),source=source,weights=sha(fit.model_path('full',seed)),
                 initial=sha(fit.q.encode_path(seed,tag)) if tag in DEV else sha(ROOT/'bank'/f'{tag}.npz')))
        print('frames',seed,tag,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2:])
