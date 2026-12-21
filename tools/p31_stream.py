"""Stateful single-sample simulator, 12 holds per task. Never transmits motion."""
import argparse,ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from p19_bench import digest
from p26_predict import history_fit
from p25_prepare import reconstruct
from p27_features import simulate
from p27_model import history
from p26_model import tensor
import p21_cache as pc
from p28_eval import norm
from p29_fit import infer
from p30_features import models,proposals
from p31_control import VERSION,policy,args_for,NAMES,SEEDS
from p31_data import compile_lib

SRC=Path(__file__).with_suffix(".cpp")
SIGN={**VERSION,SRC.name:digest(SRC),Path(__file__).name:digest(Path(__file__))}


@lru_cache(None)
def api(u):
    f=compile_lib(u,SRC,SIGN)
    f.begin31.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*5
    f.begin31.restype=ct.c_void_p
    f.advance31.argtypes=[ct.c_void_p,ct.c_int,ct.c_double,ct.c_double,ct.c_void_p]
    f.advance31.restype=ct.c_int
    f.end31.argtypes=[ct.c_void_p];f.end31.restype=None
    return f


@torch.inference_mode()
def estimate(x,d,b,rx,model):
    if rx.shape!=(240,8) or not np.isfinite(rx).all() or not np.isin(rx[:,4],[0.,1.]).all():
        raise ValueError("invalid simulator history")
    if not np.allclose(rx[:,3],.002) or not np.all(rx[:,7]==0) or (rx[:,4]==0.).sum()<2:
        raise ValueError("P29 startup history ABI required")
    a=history_fit(x,rx)
    z=proposals(x,b,a["rx"],a["p"],a["extra"])
    a.update(extra=z["impact_extra"],errors=z["impact_errors"],plan=np.zeros((1,7,200)),gain=np.zeros((1,7)))
    raw=simulate(d,a,5)
    w=infer(model,history(dict(a,hist=raw["hist"])),tensor(raw["action"]))[0]
    parts=[reconstruct(pc.native(x),a["rx"],a[k])[0] for k in ("p","extra")]
    return np.concatenate(parts,1)[0],np.concatenate([a["p"],a["extra"]],1)[0],norm(w)[0]


class Stream:
    def __init__(self,u,est,reference,nets,rule="risk"):
        self.lib=api(u);self.ctx=None
        if rule not in NAMES[:9]:raise ValueError(rule)
        _,method,cut,head=args_for(NAMES.index(rule),nets)
        v=[np.ascontiguousarray(a,dtype=np.float64) for a in (*est,reference,head)]
        if [a.shape for a in v]!=[(8,19),(8,16),(8,),(200,),(1763,)] or not all(np.isfinite(a).all() for a in v):
            raise ValueError("invalid state")
        if not np.isin(v[1][:,7],[1,2,3,4]).all() or v[2].min()<0 or not np.isclose(v[2].sum(),1.):
            raise ValueError("invalid lag or probability")
        self.ctx=self.lib.begin31(method,cut,*(a.ctypes.data for a in v))
        self.values=np.empty(32);self.ptr=self.values.ctypes.data

    def step(self,tick=-1,angle=0.,current=0.):
        if self.ctx is None:raise ValueError("closed stream")
        if not -1<=tick<200:raise ValueError("out-of-range source tick")
        action=self.lib.advance31(self.ctx,int(tick),float(angle),float(current),self.ptr)
        if action<0:raise ValueError("invalid sample or task already complete")
        return action

    def __enter__(self):return self

    def __exit__(self,*args):
        if self.ctx is not None:self.lib.end31(self.ctx);self.ctx=None


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","u","input","output"):p.add_argument(k,type=Path)
    p.add_argument("--rule",choices=NAMES[:9],default="risk")
    p.add_argument("--seed",type=int,choices=SEEDS,default=5101)
    a=p.parse_args();torch.set_num_threads(1)
    with np.load(a.input,allow_pickle=False) as z:
        if set(z.files)!={"rx","ref","arrivals"}:raise ValueError("rx, ref, arrivals only")
        rx,ref,arr=z["rx"],z["ref"],z["arrivals"]
    if arr.shape!=(12,3) or not np.isfinite(arr).all():raise ValueError("12 finite, aligned records required")
    nets=policy(a.u,a.seed)
    init=estimate(a.x,a.d,a.b,rx,models(a.c)[SEEDS.index(a.seed)][0])
    choices=[];status=[]
    with Stream(a.u,init,ref,nets,a.rule) as stream:
        for j,(source,q,i) in enumerate(arr):
            if int(source)!=source or source>=17*j:raise ValueError("future or fractional sample")
            choices.append(stream.step(int(source),q,i));status.append(stream.values.copy())
    with a.output.open("xb") as f:np.savez_compressed(f,choices=choices,values=status)
    print("offline decisions",choices)
