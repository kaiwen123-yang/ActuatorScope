"""Causal GN4 + signed response planner. CPU simulation only. No device calls.

Run this module for one synthetic call, or import Engine and Observer:
    eng = Engine(Path("local/p13/control/build"))
    m = Observer(eng, rx[:223], plan, gains, ref, committed[223:240])
    m.prepare(0, 0)
    j = m.update(rx[223:240])
    features = m.features()
    m.prepare(17, j)                  # use the ACTUAL first command index
    k = m.update(new17)
    m.close()
"""
import ctypes as ct
import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import p11_family as sim
from p11_physics import catalog

SOURCE = HERE / "p13_core.cpp"
LEGACY = HERE / "p12_core.cpp"
if not LEGACY.is_file():
    LEGACY = sim.SRC.parent / "deploy/p12_core.cpp"
FLAGS = ["-O3","-std=c++17","-fopenmp","-ffp-contract=off","-fPIC","-shared"]
B = np.ascontiguousarray(catalog("known"), dtype=np.float64)
FIELDS = dict(params=(4,16),state=(4,19),A=(4,120,2,4),innovation=(4,120,2),
              B=(4,49,20,4),base=(4,49,200),score=(4,),weight=(4,),signed=(4,49,20),
              events=(4,49,20,8),raw_cost=(4,49),cost=(4,49),rx=(120,8))


def array(a, shape):
    x = np.ascontiguousarray(a, np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"expected finite {shape}, got {x.shape}")
    return x


def packets(a, n):
    x = np.array(a, dtype=float, order="C", copy=True)
    if x.shape != (n, 8):
        raise ValueError("packet layout")
    bad = (x[:,4]!=0) | ~np.isfinite(x[:,1:]).all(1) | (x[:,3]<0)
    x[bad,1:3] = 0.
    x[bad,3] = 0.
    x[bad,4] = 1.
    x[bad,5:] = 0.
    if not np.isfinite(x).all():
        raise ValueError("invalid issued command")
    return x


class Engine:
    def __init__(self, build_dir):
        path = Path(build_dir).resolve()
        path.mkdir(parents=True,exist_ok=True)
        key = "_".join(sim.digest(x)[:12] for x in (SOURCE,LEGACY,sim.SRC))
        self.file = path / ("planner_"+key+".so")
        if not self.file.is_file():
            tmp = self.file.with_suffix(f".{os.getpid()}.so")
            subprocess.run(["g++",*FLAGS,"-I",str(LEGACY.parent),"-I",str(sim.SRC.parent),
                            str(SOURCE),"-o",str(tmp)],check=True)
            tmp.replace(self.file)
        lib = ct.CDLL(str(self.file))
        P,I = ct.c_void_p,ct.c_int
        for name, args, value in [
            ("p13_create",[P]*6+[I]*5,P), ("p13_drop",[P],None), ("p13_reserve",[P,I,I],I),
            ("p13_copy",[P],P), ("p13_preview",[P],I),
            ("p13_plan",[P,I,I,I],None), ("p13_columns",[P],None),
            ("p13_update",[P,P,P],I), ("p13_read",[P,P],None),
            ("rollout",[I]*4+[P]*7,None)]:
            f = getattr(lib,name)
            f.argtypes,f.restype = args,value
        self.lib = lib


class Observer:
    """State persists across decisions. One observer per simulated trajectory.

    Inputs use SI. Positions in base, signed, B, raw_cost and cost are mrad.
    Event channels, A and innovation use the P11D feature normalizations.
    score is the prefix loss. weight includes new residual weights.
    """
    def __init__(self,engine,rx_prefix,plan,gain,ref,committed,cut=223,*,
                 modes=4,gn=True,signed=True,seven=False,events=True):
        if not 177<=cut<=223 or modes not in (1,4):
            raise ValueError("cut or mode count")
        self.engine,self.lib = engine,engine.lib
        self.modes,self.cut,self.signed,self.events = modes,cut,signed,events
        inputs = (B, array(plan,(7,200)), array(gain,(7,)), array(ref,(200,)),
                  packets(rx_prefix,cut), array(committed,(240-cut,)))
        self.ptr = self.lib.p13_create(*(x.ctypes.data for x in inputs),cut,modes,signed,gn,seven)
        self.t = -17
        self.ready = False
        self._phase = "initial"
        self.indices = np.full(3,-1,np.int32)

    def reserve(self,t,last):
        if (not self.ptr or t!=self.t+17 or not 0<=t<=187 or not 0<=last<7
                or (t>0 and not self.ready)):
            raise ValueError("nonsequential control request")
        self.t,self.last,self.ready = int(t),int(last),False
        self.backup = self.lib.p13_reserve(self.ptr,self.t,self.last)
        self._phase="reserve"
        return self.backup

    def plan(self):
        if self._phase!="reserve" or not self.ptr:
            raise ValueError("call reserve first")
        self.lib.p13_plan(self.ptr,self.t,self.last,self.events)
        self._phase="plan"
        return self.lib.p13_preview(self.ptr)//7

    def derivatives(self):
        if self._phase!="plan" or not self.ptr:
            raise ValueError("call plan first")
        if self.signed:
            self.lib.p13_columns(self.ptr)
        self._phase="derivatives"

    def prepare(self,t,last):
        self.reserve(t,last)
        self.plan()
        self.derivatives()
        return self.backup

    def update(self,rx):
        if not self.ptr or self.t<0 or self.ready or self._phase!="derivatives":
            raise ValueError("prepare outstanding plan before updating")
        late = packets(rx,240-self.cut if self.t==0 else 17)
        if not self.lib.p13_update(self.ptr,late.ctypes.data,self.indices.ctypes.data):
            raise FloatingPointError("nonfinite correction")
        self.ready=True
        self._phase="received"
        self.pair=int(self.indices[2])
        return self.pair//7

    def features(self):
        if not self.ptr or not self.ready:
            raise ValueError("no completed prediction")
        values = {k:np.empty(shape) for k,shape in FIELDS.items()}
        raw = (ct.c_void_p*len(values))(*(v.ctypes.data for v in values.values()))
        self.lib.p13_read(self.ptr,raw)
        return {k:(v if k=="rx" else v[:self.modes]) for k,v in values.items()}

    def fork(self):
        if not self.ptr or not self.ready:
            raise ValueError("fork only after an actual observation update")
        other = copy.copy(self)
        other.indices = self.indices.copy()
        other.ptr = self.lib.p13_copy(self.ptr)
        return other

    def close(self):
        if self.ptr:
            self.lib.p13_drop(self.ptr)
            self.ptr=None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


if __name__=="__main__":
    eng=Engine(HERE.parents[1]/"local/p13/control/build")
    d=sim.load("validation")
    u=sim.design(512)[0][0]
    with Observer(eng,d["rx"][0,:223],d["plan"][0],d["gain"][0],d["ref"][0],u[223:]) as m:
        m.prepare(0,0)
        print("first index",m.update(d["rx"][0,223:]),"pair",m.pair)
        print({k:v.shape for k,v in m.features().items()})
