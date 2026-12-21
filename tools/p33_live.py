"""Native risk veto with online-only inputs. One task per context. No device or transport."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from p33_propose import SRC as OFFER,e
from p33_risk import CODE as BASE,load,sha

SRC=Path(__file__).with_suffix(".cpp")
CODE={**BASE,SRC.name:sha(SRC),Path(__file__).name:sha(Path(__file__))}


def budget(rec):
    limit=(rec["grid"][-1]["harm"]+1)//2
    candidates=[r for r in rec["grid"] if r["kept"]>0 and r["harm"]<=limit and r["tail"]<=0.]
    chosen=min(candidates,key=lambda r:r["objective"])
    assert chosen["q"]==.5
    return chosen


@lru_cache(None)
def api(z):
    body=e.merged(20)+e.SRC.read_text()+OFFER.read_text()+SRC.read_text()
    lib=e.compile32(z,20,"stream",body,CODE)
    p=ct.c_void_p;d=ct.c_double
    lib.init33.argtypes=[d,d,d]+[p]*7;lib.init33.restype=p
    lib.tick33.argtypes=[p,ct.c_int,d,d,p];lib.tick33.restype=ct.c_int
    lib.end33.argtypes=[p];lib.end33.restype=None
    return lib


def policy33(u,v,z,rec,sid):
    assert rec["code"]==BASE and rec["lock"]==sha(z/"private/gate.json")
    _,th,cut,inc,six=e.rules(u,v,sid)["six"]
    tail,mu,sd=load(z,rec["models"][sid])
    risk=np.concatenate([mu,sd,*[p.detach().numpy().ravel() for p in tail.parameters()]])
    return th,cut,budget(rec)["cuts"][sid],inc,six,risk


class Stream:
    def __init__(self,z,belief,ref,policy):
        self.lib=api(z);self.ptr=None
        th,cut,veto,*nets=policy
        vals=[np.ascontiguousarray(v,dtype=np.float64) for v in (*belief,ref,*nets)]
        if [a.shape for a in vals]!=[(8,19),(8,16),(8,),(200,),(1763,),(3395,),(2443,)]:raise ValueError("shape")
        if not all(np.isfinite(a).all() for a in vals) or not np.isfinite([th,cut,veto]).all():raise ValueError("nonfinite")
        if not np.isin(vals[1][:,7],[1,2,3,4]).all() or (vals[2]<0.).any() or not np.isclose(vals[2].sum(),1.):
            raise ValueError("invalid posterior")
        self.ptr=self.lib.init33(th,cut,veto,*(a.ctypes.data for a in vals))
        self.state=np.empty(7);self.buf=self.state.ctypes.data

    def step(self,source=-1,angle=0.,current=0.):
        if self.ptr is None or not -1<=source<200 or int(source)!=source:raise ValueError("source")
        choice=self.lib.tick33(self.ptr,int(source),float(angle),float(current),self.buf)
        if choice<0:raise ValueError("future, invalid sample or complete")
        return choice

    def __enter__(self):return self
    def __exit__(self,*args):
        if self.ptr is not None:self.lib.end33(self.ptr);self.ptr=None
