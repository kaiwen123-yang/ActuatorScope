"""Separate the low-level Python feedback from the high-level solver and reuse identical geometry."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from multiprocessing import get_context
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace as Box
from time import perf_counter
import numpy as np
from mx_yadirect import bound
import vd_world,vg_live
from mx_core import Geometry
from mx_vbfit import models,setup
from dx_horizon import expansion_by_stamp
def capture(a):
    p=a.ctrl.pi
    ctrl=Box(pi=Box(**{k:deepcopy(getattr(p,k))for k in ("committed","previous_error","step","ki","lateral","last","preview","mass","integral")}),
             offset=a.ctrl.offset.copy(),adjust=a.ctrl.adjust)
    old=vg_live.Copy(a.obs.filter.obs.device.o)
    return Box(coef=a.coef.copy(),j=a.j,ref=deepcopy(a.ref),ctrl=ctrl,q0=a.geom.q0.copy(),
                obs=Box(filter=Box(obs=Box(device=Box(o=old)))))
@lru_cache(4)
def expansion(shape,ref,first):
    # Expansion depends only on the known joint reference and time stamp.
    return expansion_by_stamp(dict(qr=np.frombuffer(ref,dtype=np.float64).reshape(shape)),first)
def lookup(r,first):
    x=r["qr"]
    assert x.dtype==np.float64
    return expansion(x.shape,x.tobytes(),first)
build=bound(vd_world.make,expansion_by_stamp=lookup)
worlds=bound(vd_world.world_set,make=build)
solve=bound(vg_live.update,search=vg_live.fast,world_set=worlds)
def init():
    global nets,executor
    setup(70901);nets={"paired":models("paired")}
    executor=ThreadPoolExecutor(18)
def precompute(qr,start):
    co=lookup({"qr":qr},start)
    return co.shape
def forecast(a,obs,k,d):
    a.geom=Geometry(a.q0);vg_live.thread.pool=executor
    u,v,c=solve(a,obs,None,k,nets,"paired",d,True,2)
    return u,perf_counter(),c
class Planner:
    def __init__(self,workers=1):
        assert workers==1
        self.high=ProcessPoolExecutor(1,mp_context=get_context("spawn"),initializer=init)
    def __enter__(self):
        global active
        active=self
        return self
    def __exit__(self,*exc):
        self.high.shutdown(wait=True)
    def submit(self,fn,pool,a,h,k,unused,d):
        job=self.high.submit(forecast,a,h,k,d)
        if k in (1,24):
            self.high.submit(precompute,a.ref["qr"].copy(),25 if k==1 else 33)
        return job
def controller(*args,**kw):
    a=vg_live.controller(*args,**kw)
    original=a.start_step
    def start(*x):
        original(*x)
        active.high.submit(precompute,a.ref["qr"].copy(),2)
    a.start_step=start
    return a
live_trial=bound(vg_live.trial,capture=capture,controller=controller)
def trial(s,r,i,b,high,pool,timed=True,record=None):
    fn=live_trial if record is None else vg_live.trial
    return fn(s,r,i,b,high,pool,timed,record)
verify_case=bound(vg_live.verify_case,trial=trial)
