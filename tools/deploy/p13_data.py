"""Private evaluation boundary. Never pass this object to a predictor."""
import copy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from p11_family import simulate


def truth49(d):
    """True two-stage response from an unchanged parent cut, SI, [n,49,200].

    j*7+k uses q-desired/gain j for 17 ticks and k for 183 ticks.
    Held target generation and the delayed local servo feedback are inside
    the simulator, with the entire copied actuator/queue state preserved.
    """
    plan, gain = d["plan"], d["gain"]
    n = len(plan)
    assert plan.shape == (n,7,200) and gain.shape == (n,7)
    first, z, _ = simulate(d["cut"], d["params"], plan[:,:,:17], gain)
    y, _, _ = simulate(z.reshape(-1,19), np.repeat(d["params"],7,0),
                       np.repeat(plan[:,:,17:],7,0), np.repeat(gain,7,0))
    return np.concatenate((np.repeat(first,7,1),y.reshape(n,49,183)),axis=2)


class SelectedPlant:
    """An isolated simulation, one realized action per 17 ms issue slot.

    d has full rows, with parent identifiers and optional drive index.
    The default row layout is A,B for each of four drives. When passing
    a subset that starts inside a parent, supply drive explicitly.
    """
    def __init__(self,d,i,q=False,drive=None):
        pid = int(d["parent"][i])
        if drive is None:
            drive = i%8//2
        seed = [12121671 if q else 111216,2,pid,int(drive)]
        rng = np.random.default_rng(seed)
        self.source = np.maximum.accumulate(np.arange(200)-rng.integers(1,4,200))
        self.stale = np.diff(self.source,prepend=-1)==0
        self.stale[:3] = True
        self.stale[3] = False
        self.noise = rng.normal(0.,.15,(200,2))
        self.x = d["cut"][i:i+1].copy()
        self.p = d["params"][i:i+1].copy()
        self.plan = d["plan"][i]
        self.gain = d["gain"][i]
        self.previous = d["rx"][i,-1].copy()
        self.sensor = np.zeros((3,2))
        self.t=0

    def fork(self):
        # All mutable state arrays are replaced, never updated in place.
        return copy.copy(self)

    def step(self,j):
        t=self.t
        if not 0<=j<7 or t>=200:
            raise ValueError("invalid first action or finished trajectory")
        u=self.plan[j,t:t+17]
        count=len(u)
        y,z,tr=simulate(self.x,self.p,u[None,None],self.gain[j:j+1,None],True)
        self.x=z[:,0]
        observed=np.concatenate([self.sensor,tr[0,0,:,:2]],axis=0)
        self.sensor=observed[-3:].copy()
        stamp=self.source[t:t+count]
        ix=stamp-t+3
        assert (ix>=0).all() and (stamp<np.arange(t,t+count)).all()
        units=self.previous[6]*np.array([1.,100.])
        quant=np.rint(observed[ix]/units+self.noise[stamp.clip(0)])*units
        if t==0:
            quant[:3]=self.previous[[1,5]]
        angle,current=quant.T
        velocity=np.diff(angle,prepend=self.previous[1])*1000.
        age=np.where(self.previous[7]==1,np.arange(t,t+count)-stamp,2)
        packet=np.stack([u,angle,velocity,age*.001,self.stale[t:t+count],current,
                         np.full(count,self.previous[6]),np.full(count,self.previous[7])],axis=1)
        self.previous=packet[-1]
        self.t+=count
        return packet,y[0,0]
