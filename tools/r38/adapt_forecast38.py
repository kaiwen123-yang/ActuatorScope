"""Historical fit and held trajectory prediction. This entry point opens no evaluation labels."""
from pathlib import Path
import sys,time,hashlib
import numpy as np
import torch as t
from core38 import D,SRC,SEEDS,sha,read,write,load,save,signed
from adapt_data38 import B,TAGS,KINDS,CASES,assign,get
from adapt38 import options,select,signals,apply,MODES,NTIME
import adapt38
import latent_predict38 as frozen
from latent_data38 import N
import laws37
from predict38 import HELD
import transfer38 as real

LOCK=B/"tables/locked.json"


def signatures():
    return dict(program=signed(__file__,adapt38.__file__,SRC/"adapt_data38.py",SRC/"latent38.cu",
          SRC/"latent_observer38.py",SRC/"transfer38.py"),weights={str(k):frozen.signature("belief",k)for k in SEEDS},
          initial=sha(B/"data/groups.json"),library=hashlib.sha256(options().tobytes()).hexdigest(),
          measurements=sha(real.DIR/"inputs.json"))


@t.inference_mode()
def forecast(net,v,device_data=False):
    # Current state is frozen BEFORE selecting the common program on strictly earlier windows.
    p,z,_=net.state(signals(v),frozen.tensor(v["packet"][:,48:]))
    prev=frozen.tensor(v["cmd"][:,-1])
    packet=frozen.tensor(v["packet"][:,-1])
    given=frozen.tensor(v["open"])
    t.cuda.synchronize()
    tic=time.perf_counter()
    d=select(net,v)
    t.cuda.synchronize()
    compute=time.perf_counter()-tic
    theta=frozen.tensor(options())
    zero=t.zeros_like(d["fit"])
    extra={"mass":p,"moment":(p*z[...,23]).sum(1)}
    if not device_data:
        target=frozen.tensor(v["ref"])
        blank=p.new_zeros(len(p),3,50)
        coef=laws37.config(HELD,"cuda")
    result={**d,**extra}
    for method in MODES:
        param=theta[zero if method=="nominal"else d["guard"if method=="guard_zero"else method]]
        current=z.clone()
        if method=="guard_zero":
            current[...,23]=0.
        values=apply(current,prev,given,param)
        mean=lambda y:(y*p[:,None,:,None,None]).sum(2)
        result[method+"_open"]=mean(values[...,1:7])
        if device_data:
            continue
        seq=apply(current,prev,blank,param,packet,target,coef)
        result[method+"_sequence"]=mean(seq[...,:7])
        q,s,i=seq[...,4],seq[...,5],seq[...,6]
        rms=lambda y:y.square().mean(-1).sqrt()
        cost=t.stack((1000.*rms(q-target[:,None,None]),abs(i).amax(-1),rms(i),abs(s).amax(-1),rms(s)),-1)
        result[method+"_expected"]=(cost*p[:,None,:,None]).sum(2)
    return {k:v.cpu().numpy() for k,v in result.items()},compute


def batch(net,v,idx,ak=False):
    pieces=[]
    cost=0.
    for j in range(0,len(idx),96):
        cur=idx[j:j+96]
        subset={k:x[cur]for k,x in v.items()if k in ("cmd","packet","coast","rx","context","evidence","open","ref")}
        x,elapsed=forecast(net,subset,ak)
        pieces.append(x)
        cost+=elapsed
    return {k:np.concatenate([v[k] for v in pieces])for k in pieces[0]},cost


def estimate(tag,kind,seed,nets,version):
    key=f"{tag}_{kind}_{seed}"
    ak=tag=="ak"
    p=(B/("ak" if ak else "forecast"))/(key+".npz")
    meta=p.with_suffix(".json")
    if meta.exists():
        r=read(meta)
        assert r["source"]==version and r["sha"]==sha(p)
        return sha(meta)
    v=real.inputs(kind) if ak else get(tag,kind)
    if ak:
        out,elapsed=batch(nets[seed],v,np.arange(len(v["cmd"])),True)
    else:
        out={}
        elapsed=0.
        distribution=assign(tag)
        for s in SEEDS:
            idx=np.flatnonzero(distribution==s)
            values,seconds=batch(nets[s],v,idx)
            elapsed+=seconds
            for k,a in values.items():
                if k not in out:
                    out[k]=np.empty((len(distribution),*a.shape[1:]),a.dtype)
                out[k][idx]=a
        if tag=="ad_future":
            for x in out.values():
                np.testing.assert_allclose(x[::2],x[1::2],atol=2.e-5,rtol=2.e-5)
        if kind=="late":
            base=load(p.with_name(tag+"_standard_0.npz"),"fit","timing","calibration_before","calibration_after")
            for k,a in base.items():
                np.testing.assert_array_equal(out[k],a)
    unmodified=out["guard"]==0
    for suffix in (("open",) if ak else ("open","sequence","expected")):
        np.testing.assert_array_equal(out["guard_"+suffix][unmodified],out["nominal_"+suffix][unmodified])
    assert np.all((out["timing"]>=0)&(out["timing"]<NTIME))
    save(p,**out)
    write(meta,dict(source=version,sha=sha(p),rows=len(v["cmd"]),batch_search_seconds=elapsed))
    print("locked",key,len(v["cmd"]),round(elapsed,2),flush=True)
    return sha(meta)


def run():
    frozen.setup()
    version=signatures()
    pilot=read(B/"tables/calibration_pilot.json")
    assert pilot["program"]==sha(adapt38.__file__) and pilot["hash"]==version["library"]
    nets={s:frozen.network("belief",s)for s in SEEDS}
    dirs={}
    for wave in real.wave.WAVES:
        for seed in SEEDS:
            dirs[f"ak_{wave}_{seed}"]=estimate("ak",wave,seed,nets,version)
    for tag,kind in CASES:
        dirs[f"{tag}_{kind}_0"]=estimate(tag,kind,0,nets,version)
    assert len(dirs)==18 and signatures()==version
    write(LOCK,dict(signatures=version,files=dirs))


if __name__=="__main__":
    run()
