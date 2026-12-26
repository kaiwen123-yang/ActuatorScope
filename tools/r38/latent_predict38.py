"""Predeclare and sign open-loop and own-feedback forecasts without reading future labels."""
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import torch as t
import numpy as np

from core38 import D,SRC,DOC,SEEDS,SPEC,save,write,read,signed,sha,raw,physical,checked,load
from latent_data38 import N,FORECAST
import latent_observer38 as ob
import latent_mechanics38 as dyn
import predict38 as old
import laws37

ANALYSIS=("map","collapse","uniform","zeroext","blind4")
FRESH=(*ob.METHODS,*ANALYSIS)
MODELS={**{k:SEEDS for k in FRESH},**old.MODELS}
PAIRS=tuple((m,s)for m,seeds in MODELS.items()for s in seeds)
STORE=N/"pred"
SIG=STORE/"locked.json"
SCORE=N/"results"
FIELDS=("context","coast","rx","evidence")
assert len(MODELS)==23 and len(PAIRS)==67


def setup():
    old.setup()
    t.cuda.set_per_process_memory_fraction(.098)
    assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    cu=SRC/"latent_blind38.cu"
    code=cu.read_bytes()+(SRC/"latent38.cu").read_bytes()+arch.encode()
    lib=N/"tmp"/("follow_"+hashlib.sha256(code).hexdigest()[:20]+".so")
    with (N/"tmp/nvcc.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(".part")
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(cu),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).skip_observations
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    return f


def propagate(z,last,cmd):
    a,b,c=(v.float().contiguous() for v in (z,last,cmd))
    n,w,d=a.shape
    assert d==24 and b.shape==(n,) and c.shape[0]==n and c.ndim==2
    assert all(v.is_cuda and v.device.index==t.cuda.current_device() for v in (a,b,c))
    out=t.empty_like(a)
    rc=kernel()(n,w,c.size(1),a.data_ptr(),b.data_ptr(),c.data_ptr(),out.data_ptr(),
                t.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError("CUDA state propagation failed")
    return out


def tensor(a):
    return t.as_tensor(np.ascontiguousarray(a,dtype="f"),device="cuda")


def actual_name(m):
    return "belief" if m in ANALYSIS else m


def network(m,s):
    return ob.fetch(actual_name(m),s) if m in FRESH else old.network(m,s)


def signature(m,s):
    if m not in FRESH:
        return old.signature(m,s)
    label=actual_name(m)
    return dict(model=sha(N/"models"/f"{label}_{s}.pt"),
        code=signed(ob.__file__,dyn.__file__,SRC/"latent38.cu",SRC/"latent_blind38.cu",__file__,laws37.__file__))


def snapshot(name,net,cmd,packet,b):
    omit=4 if name=="blind4" else 0
    count=cmd.shape[1]-omit
    if omit:
        trimmed={"context":b["context"],"coast":b["coast"][:,:count-48],
                 "rx":b["rx"][:,:count-48],"evidence":b["evidence"][:,:(count-48)//8]}
    else:
        trimmed={k:b[k]for k in FIELDS}
    features=ob.signals(cmd[:,:count],packet[:,:count],trimmed)
    p,z,h=net.state(t.from_numpy(features).cuda(),tensor(packet[:,48:count]))
    if omit:
        z=propagate(z,tensor(cmd[:,count-1]),tensor(cmd[:,count:]))
    if name=="zeroext":
        z=z.clone()
        z[...,23]=0.
    if name in ("uniform","map","collapse"):
        # External estimates and all trajectory predictions use the same effective mixture.
        p,z=net.mixture(p,z,name)
    return p,z,h


def latent(name,net,b):
    cmd,packet=b["cmd"],b["packet"]
    p,z,h=snapshot(name,net,cmd,packet,b)
    prev=tensor(cmd[:,-1])
    obs=tensor(packet[:,-1])
    plans=tensor(b["open"])
    w,y=net.given(p,z,h,prev,obs,plans)
    ref=tensor(b["ref"])
    coeff=laws37.config(old.HELD,ref.device)
    delta=ref.new_zeros(len(ref),len(coeff),ref.size(1))
    mass,seq=net.control(p,z,h,prev,obs,ref,delta,coeff)
    assert t.equal(mass,w)
    seq=seq[...,:7]
    t.testing.assert_close(w.sum(1),t.ones_like(w[:,0]),atol=2.e-6,rtol=0.)
    assert float(w.min())>=0.
    t.testing.assert_close(seq[:,:,:,0,0],seq[:,:,:1,0,0].expand(-1,-1,seq.size(2)),atol=1.e-6,rtol=0.)
    q,s,i=seq[...,4],seq[...,5],seq[...,6]
    rms=lambda x:x.square().mean(-1).clamp_min(1.e-18).sqrt()
    cost=t.stack([1000.*rms(q-ref[:,None,None]),i.abs().amax(-1),rms(i),s.abs().amax(-1),rms(s)],-1)
    expected=(cost*w[:,None,:,None]).sum(2)
    effect=cost-cost[:,:1]
    spread=((effect-(expected-expected[:,:1])[:,:,None]).square()*w[:,None,:,None]).sum(2).sqrt()
    avg=lambda a:(a*w[:,None,:,None,None]).sum(2)
    result=dict(open=avg(y),sequence=avg(seq),expected=expected,spread=spread,
                external=(z[...,23]*p).sum(1),current_state=(z*p[...,None]).sum(1))
    if p.size(1)==6:
        result.update(class_mass=p)
    return {k:v.float().cpu().numpy()for k,v in result.items()}


def partial(m,net,b):
    return latent(m,net,b) if m in FRESH else old.partial(m,net,b)


def file(m,s,tag):
    return STORE/f"{m}_{s}_{tag}.npz"


@t.inference_mode()
def run(m,s):
    assert (m,s) in PAIRS
    net=network(m,s)
    stamp=signature(m,s)
    digest={}
    start=time.perf_counter()
    for tag in FORECAST:
        x=old.inputs(tag)
        n=len(x["cmd"])
        out=[partial(m,net,{k:v[j:j+256] for k,v in x.items()})for j in range(0,n,256)]
        values={k:np.concatenate([a[k] for a in out]) for k in out[0]}
        assert values["open"].shape==(n,8,10,6) and values["sequence"].shape==(n,3,50,7)
        np.testing.assert_allclose(values["open"][:,1,:2],values["open"][:,3,:2],rtol=1.e-5,atol=2.e-5)
        f=file(m,s,tag)
        save(f,**values)
        digest[tag]=[sha(f),sha(raw(tag)),sha(physical(tag))]
        print(m,s,tag,n,flush=True)
    assert stamp==signature(m,s)
    write(STORE/f"{m}_{s}.json",dict(source=stamp,files=digest,laws=[list(x)for x in old.HELD],
        seconds=time.perf_counter()-start,peak_mib=t.cuda.max_memory_allocated()//2**20))


def lock():
    who={}
    for m,s in PAIRS:
        f=STORE/f"{m}_{s}.json"
        a=read(f)
        assert signature(m,s)==a["source"] and a["laws"]==[list(x)for x in old.HELD]
        for tag in FORECAST:
            assert a["files"][tag]==[sha(file(m,s,tag)),sha(raw(tag)),sha(physical(tag))]
        who[f.stem]=sha(f)
    write(SIG,dict(predictors=who,files=len(who)*len(FORECAST),laws=[list(x)for x in old.HELD]))
    print("locked",len(who)*len(FORECAST))


@t.inference_mode()
def pilot():
    b={k:v[:16]for k,v in old.inputs("pilot_shift").items()}
    rows=[]
    for m in FRESH:
        t.manual_seed(6101)
        model=ob.Observer(actual_name(m)).eval().cuda()
        a=partial(m,model,b)
        for v in a.values():
            np.testing.assert_allclose(v[::2],v[1::2],rtol=1.e-5,atol=3.e-5)
        other=dict(b,ref=b["ref"].copy())
        other["ref"][:,11:]*=-.5
        z=partial(m,model,other)
        np.testing.assert_array_equal(a["sequence"][:,:,:11],z["sequence"][:,:,:11])
        np.testing.assert_array_equal(a["open"],z["open"])
        assert np.max(abs(a["sequence"][:,:,11:]-z["sequence"][:,:,11:]))>.001
        if m=="blind4":
            altered={k:v.copy() for k,v in b.items()}
            for key in ("packet","coast","rx"):
                altered[key][:,-4:]*=-.7
            altered["evidence"][:,-1]+=5.
            q=partial(m,model,altered)
            for key in ("open","external","current_state","class_mass"):
                np.testing.assert_array_equal(q[key],a[key])
            # Remove the final 4 packets, replay only the commands, then append another 6.
            ref={k:b[k] for k in FIELDS}
            p,w,h=snapshot("belief",model,b["cmd"],b["packet"],ref)
            cmd=tensor(b["open"][:,0])
            prev=tensor(b["cmd"][:,-1])
            post=propagate(w,prev,cmd[:,:4])
            left=dyn.predict(w,prev,cmd[:,None])
            right=dyn.predict(post,cmd[:,3],cmd[:,None,4:])
            t.testing.assert_close(left[:,:,:,4:],right,atol=1.e-7,rtol=0.)
        rows.append(dict(method=m,histories=16,prefix=11))
    write(SCORE/"prediction_pilot.json",dict(cases=rows,source=signed(__file__,SRC/"latent_blind38.cu")))
    print("verified",len(rows))


if __name__=="__main__":
    op=sys.argv[1]
    if op=="lock":
        lock()
    else:
        setup()
        pilot() if op=="pilot" else run(op,int(sys.argv[2]))
