"""MX: common plant. D57 offline simulation. All arrays SI, host times integer ms."""
import ctypes as ct
import fcntl
from functools import lru_cache
from pathlib import Path
import hashlib
import os
import subprocess as sp
import sys

import numpy as np

TOP=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(TOP),str(TOP/"tools"),str(TOP/"tools/r36")]
import sixplant as plant
from sixplant import mj
from common import RUN,sha,save,write
from base39 import export

DIR=RUN/"r39"/"abcnext"
SRC=Path(__file__).resolve().parent
PERIOD=50
COMPLIANCE=1/plant.KP+1/plant.K
assert __debug__ and not os.environ.get("PYTHONOPTIMIZE")
assert mj.__version__=="3.3.0"

@lru_cache(None)
def native():
    folder=DIR/"build"
    folder.mkdir(exist_ok=True,parents=True)
    cpp=SRC/"mx_step.cpp"
    root=Path(mj.__file__).parent
    path=folder/("step_"+sha(cpp)[:24]+".so")
    with (folder/"compile.lock").open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".pending"+str(os.getpid()))
            sp.run(["g++","-std=c++17","-O3","-ffp-contract=off","-Wall","-Wextra","-Werror",
                    "-fPIC","-shared",str(cpp),"-I"+str(root/"include"),str(root/"libmujoco.so.3.3.0"),
                    "-Wl,-rpath,"+str(root),"-o",str(tmp)],check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).mx_step
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p]*11
    return fn

def ramp(t,start,span):
    v=np.clip((t-start)/span,0.,1.)
    return v*v*(3.-2.*v)

def env_for(mode,n,plane=0.,k=0.,c=0.):
    e=np.zeros((n,16))
    e[:,0]=mode
    e[:,2:5]=[plane,k,c]
    return e

class Geometry:
    """Permitted prior from fixed kinematics, unloaded arm and observed start pose."""
    def __init__(self,q0):
        self.q0=np.array(q0,float)
        self.model=plant.robot(0.)
        self.data=mj.MjData(self.model)
        _,self.g0,_,self.J0,self.p0=self.terms(q0)
        self.R0=self.data.body("link6").xmat.copy()
        self.inv=self.invJ(self.J0)

    @staticmethod
    def invJ(j,lam=.02):
        return j.T@np.linalg.inv(j@j.T+lam**2*np.eye(3))

    def terms(self,q,w=None):
        return plant.terms(self.model,self.data,q,np.zeros(6) if w is None else w)

    def ik(self,target,guess):
        q=guess.copy()
        for _ in range(6):
            *_,j,p=self.terms(q)
            if np.linalg.norm(target-p)<1.e-9:break
            q=q+self.invJ(j,.002)@(target-p)
        return q

    def compensate(self,q,ext):
        _,g,_,j,_=self.terms(q)
        return q+COMPLIANCE*(g-self.g0-j.T@ext)

class Arm:
    """An attached mass affects actual dynamics but not the nominal servo gravity bias."""
    def __init__(self,q0,delta,mass=0.,sub=2,delay=None):
        self.geo=geo=Geometry(q0)
        self.mass=float(mass)
        self.model=plant.robot(self.mass)
        self.data=mj.MjData(self.model)
        self.link=self.model.body("link6").id
        self.sub=sub
        self.fn=native()
        self.delay=np.array(plant.DELAY_MS if delay is None else delay,dtype=np.int64)
        assert self.delay.shape==(6,) and min(self.delay)>=0 and max(self.delay)<PERIOD
        self.old=np.tile(q0,(int(max(self.delay)),1))
        self.a0=geo.q0+geo.g0/plant.K
        self.x=np.concatenate([self.a0,np.zeros(6),geo.q0,np.zeros(6),geo.g0/plant.KT,[geo.p0[2],0.]])
        par=np.stack([plant.JROT,plant.K,plant.D*(1+delta[1]),plant.BA,plant.KT,
                      plant.KP*(1+delta[0]),plant.KD,plant.RATE,plant.BETA,plant.CAP])
        assert par.shape==(10,6) and (par>0).all() and geo.q0.shape==(6,)
        self.args=[np.ascontiguousarray(v,dtype="d") for v in (
            par,geo.q0,self.a0,geo.g0,plant.POINT,geo.p0,geo.R0)]
        self.addr=[a.ctypes.data for a in self.args]
        self.index=np.arange(6)

    def state(self):
        return self.x.copy(),self.old.copy()

    def restore(self,state):
        x,queue=state
        assert x.shape==self.x.shape and queue.shape==self.old.shape
        self.x[:]=x
        self.old[:]=queue

    def step(self,command,env):
        e=np.ascontiguousarray(env,dtype="d")
        n=len(e)
        assert n>0 and e.shape==(n,16)
        u=np.asarray(command,dtype="d")
        if u.shape==(6,):u=np.broadcast_to(u,(n,6))
        assert u.shape==(n,6) and np.isfinite(u).all() and np.isfinite(e).all()
        tape=np.concatenate((self.old,u))
        idx=np.arange(len(self.old),len(tape))[:,None]-self.delay
        effective=np.ascontiguousarray(tape[idx,self.index])
        self.old[:]=tape[n:]
        out=np.empty((n,75))
        rc=self.fn(self.model._address,self.data._address,n,self.sub,self.link,
                   *self.addr,effective.ctypes.data,e.ctypes.data,self.x.ctypes.data,out.ctypes.data)
        if rc or not np.isfinite(out).all():raise ValueError(("integration",rc))
        return out

def clip_command(raw,last,q0,radius=.12,slew=.025):
    u=np.clip(raw,np.maximum(last-slew,q0-radius),np.minimum(last+slew,q0+radius))
    return u,bool(np.max(abs(raw-u))>1e-10)

def source_files():
    return [SRC/"mx_step.cpp",SRC/"mx_core.py",SRC/"base39.py",TOP/"tools/r36/common.py",
            TOP/"tools/r36/sixplant.py",TOP/"tools/p11_arm_sim.py",TOP/"config/r36.json",
            *[RUN/"data/h"/k for k in sorted(plant.rig.SOURCES)]]

def source_digest(files):
    return hashlib.sha256("".join(sha(p) for p in files).encode()).hexdigest()
