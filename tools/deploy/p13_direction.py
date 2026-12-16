"""Directional C++ controller. Use independent output and build directories."""
import argparse
import ctypes as ct
from pathlib import Path
from types import FunctionType
import sys

import numpy as np

import p13_run as base
import p13_runtime as native
from p13_runtime import Observer, sim
from p13_data import SelectedPlant

SOURCE = Path(__file__).with_suffix(".cpp")


class DirectionEngine(native.Engine):
    def __init__(self, build_dir):
        source = native.SOURCE
        try:
            native.SOURCE=SOURCE
            super().__init__(Path(build_dir)/sim.digest(source)[:16])
        finally:
            native.SOURCE=source
        fn=self.lib.p13_direction
        fn.argtypes=[ct.c_void_p]*3
        fn.restype=ct.c_int


class DirectionObserver(Observer):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.trace=np.zeros(12,np.int32)
        self.direction=np.empty((self.modes,4))

    def derivatives(self):
        if self.t:
            self.trace[self.t//17-1]=self.last
        if self._phase!="plan" or not self.ptr or not self.signed:
            raise ValueError("a signed forecast has to be prepared first")
        if not self.lib.p13_direction(self.ptr,self.trace.ctypes.data,self.direction.ctypes.data):
            raise ArithmeticError("singular directional solve")
        self._phase="derivatives"

    def fork(self):
        clone=super().fork()
        clone.trace=self.trace.copy()
        clone.direction=self.direction.copy()
        return clone


def check(engine,cut,n=32):
    sim._LIB=engine.lib.rollout
    raw=sim.load("validation", private=True)
    errors=[]
    for i in range(n):
        plant=SelectedPlant(raw,i)
        h=raw["rx"][i]
        cmd=sim.design(512+i//8)[0][i%8]
        args=engine,h[:cut],raw["plan"][i],raw["gain"][i],raw["ref"][i],cmd[cut:],cut
        with DirectionObserver(*args) as approx, Observer(*args) as exact:
            idx=0
            incoming=h[cut:]
            for t in base.TICKS:
                exact.prepare(t,idx)
                approx.prepare(t,idx)
                choice=exact.update(incoming)
                second=approx.update(incoming)
                f,g=exact.features(),approx.features()
                for name in ("A","innovation","state","base","params","weight","events"):
                    np.testing.assert_array_equal(f[name],g[name])
                assert np.all(np.linalg.norm(approx.direction,axis=-1)<=1.+1.e-12)
                np.testing.assert_array_equal(g["signed"][:,0],0.)
                assert np.abs(g["signed"]).max()<=12.
                errors.append((float(second!=choice),np.mean((f["signed"]-g["signed"])**2),
                               np.max(abs(f["signed"]-g["signed"]))))
                # Fixed exogenous test sequence. Neither tested decision
                # controls the later feedback for this numerical diagnostic.
                idx=(i+t//17)%7
                incoming,_=plant.step(idx)
    values=np.array(errors)
    print("cut",cut,"cases",len(values),"changed",int(values[:,0].sum()),
          "correction RMS mrad",np.sqrt(values[:,1].mean()),"max",values[:,2].max(),flush=True)


def signature(args):
    cfg=base.configuration(args)
    cfg["code"].update({x.name:sim.digest(x) for x in (SOURCE,Path(__file__))})
    return cfg


def run(args):
    # Dedicated globals isolate the two experiment versions and their receipts.
    scope=dict(vars(base),Engine=DirectionEngine,Observer=DirectionObserver,configuration=signature)
    scope["METHODS"]={"dir4_49":(4,True,True,False),"signed4_49":(4,True,True,False)}
    for name in ("episode","compute","run"):
        fn=getattr(base,name)
        scope[name]=FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__)
    args.methods=["dir4_49"]
    scope["run"](args)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--cut",type=int,choices=(200,223),required=True)
    parser.add_argument("--panel",choices=("V","Q"),default="V")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--q-done",type=Path)
    parser.add_argument("--resume",action="store_true")
    cfg=parser.parse_args()
    if cfg.check:
        check(DirectionEngine(cfg.out),cfg.cut)
    else:
        run(cfg)
