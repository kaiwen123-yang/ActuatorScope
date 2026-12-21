"""Local peak estimator for offline AS-R36B. It cannot update the trajectory model."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from common import check
from simple import make

def features(x,du,h=None,plan=None):
    """N x axes x 12 x 7 history, first target change, optional frozen features and known changes."""
    x,du=np.asarray(x,float),np.asarray(du,float)
    check(x.ndim==4 and x.shape[2:]==(12,7) and du.shape==x.shape[:2],"cut")
    parts=[make(x,du)["combined"]]
    if plan is not None:
        path=np.asarray(plan,float)
        check(path.shape==(len(x),16,x.shape[1]) and np.allclose(path[:,0],du,atol=1.e-7),"plan")
        path=path.transpose(0,2,1)
        parts.extend((path,np.abs(path),np.abs(path.cumsum(2))))
    if h is not None:
        h=np.asarray(h,float)
        check(h.ndim==3 and h.shape[:2]==du.shape,"trunk")
        parts.append(h)
    f=np.concatenate(parts,2)
    check(np.isfinite(f).all(),"nonfinite")
    return f

@dataclass(frozen=True)
class LocalPeak:
    center: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    offset: np.ndarray
    needs_history_embedding: bool
    needs_plan: bool

    @classmethod
    def fit(cls,x,du,target,h=None,plan=None):
        f=features(x,du,h,plan)
        target=np.asarray(target,float)
        check(len(f)>1 and target.shape==f.shape[:2] and np.isfinite(target).all() and
              (target>=0).all(),"fit data")
        center=f.mean(0)
        scale=f.std(0,ddof=1).clip(min=1e-6)
        z=((f-center)/scale).clip(-4,4)
        bias=target.mean(0)
        weight=[]
        for j in range(f.shape[1]):
            g=z[:,j].T@z[:,j]
            g.flat[::len(g)+1]+=.1*len(f)
            weight.append(solve(g,z[:,j].T@(target[:,j]-bias[j]),assume_a="pos"))
        return cls(center,scale,np.array(weight),bias,h is not None,plan is not None)

    def predict(self,x,du,h=None,plan=None,trajectory=None):
        check((plan is not None)==self.needs_plan and (h is not None)==self.needs_history_embedding,"input rights")
        f=features(x,du,h,plan)
        check(f.shape[1:]==self.center.shape,"calibration")
        z=((f-self.center)/self.scale).clip(-4,4)
        peak=np.maximum(0.,self.offset+np.einsum("naf,af->na",z,self.weight))
        if trajectory is None:return peak
        trace=np.asarray(trajectory,float)
        check(self.needs_plan and trace.shape==(len(f),16,f.shape[1]) and np.isfinite(trace).all(),"rollout")
        return np.maximum(peak,np.abs(trace).max(1))
