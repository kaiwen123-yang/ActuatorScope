"""Three-window constrained planning on the causal six-axis observer.
All decisions here use only the replayed start, desired task path and causal filter.
"""
import warnings
from scipy.optimize import linprog,OptimizeWarning
from dx_bundle import *
from dx_evidence import *

CFILES=BFILES+("dx_control.py","dx_evidence.py")
TARGETS=np.array([0,25,50])
EPS=1.e-7
STRIDE=(.001,.00035,.00012,.00004)
def admissible(diff):
    """diff = proposed minus zero feedback, arbitrary leading dimensions."""
    return (diff[...,0]<-EPS).all(-1)&(diff[...,1:]<=EPS).all((-2,-1))

def lin(c,A,b,bounds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        v=linprog(c,A,b,bounds=bounds,method="highs",options={"threads":1,"presolve":True})
        if not v.success:
            if v.status==2:return None
            raise RuntimeError(v.message)
    return v.x

def peak_rows(y,regions,trust=.00035,guard=0.):
    # Use a derivative from every 10-ms region which can become active at this scale.
    # Duplicated regions contribute the tightest slack over overlapping windows.
    anchor=np.empty((len(regions),12))
    for w,start,r in ((2,55,L*5),(1,20,55),(0,0,20)):
        anchor[start:r]=y[w,13:]
    dist=anchor-regions[:,:,0]
    assert dist.min()>=-1e-10
    slopes=regions[:,:,1:]
    norm=np.linalg.norm(slopes,axis=2)
    safety=guard*np.repeat([.003,.002],6)
    slack=np.maximum(0.,dist-safety)
    # Geometrically reachable if change within an approximately spherical trust region.
    use=(norm>1.e-6)&(slack<=1.35*trust*norm)
    return slopes[use]/norm[use,None],slack[use]/(trust*norm[use])

def problem(y,J,regions=None,trust=.00035,guard=0.):
    M=J.reshape(75,-1)
    size=np.linalg.norm(M,axis=1)
    G=M/np.maximum(size,1.e-12)[:,None]
    keep=size>1.e-6
    keep[TARGETS]=True
    A=G[keep]
    b=np.zeros(len(A))
    if regions is not None:
        extra,slack=peak_rows(y,regions,trust,guard)
        take=slack>1.e-9
        # Zero-slack rows can be active at an alternative peak. Include those not in J.
        if (~take).any():
            ids=np.flatnonzero(~take)
            same=np.max(extra[ids]@A.T,axis=1)>1.-1.e-9
            take[ids[~same]]=True
        A=np.vstack((A,extra[take]))
        b=np.r_[b,slack[take]]
    return A,b,G[TARGETS]

def choose_directions(A,b,obj,weight=None):
    # A v + margin <= b in normalized coordinates. Margin is a dimensionless diagnostic.
    x=lin(np.r_[np.zeros(48),-1.],np.column_stack([A,np.ones(len(b))]),b,[(-1.,1.)]*48+[(0.,None)])
    if x is None or x[-1]<1.e-8:return [],0.
    axes=[x[:-1]]
    if weight is not None:
        # Alternative direction favors tracking while retaining a fraction of max margin.
        q=lin(np.asarray(weight)@obj,A,b-.30*x[-1],[(-1.,1.)]*48)
        if q is not None:axes.append(q)
    return axes,float(x[-1])

def summarize(real):
    # Shape (two integration densities, actions including baseline, windows, 25)
    d=real-real[:,:1]
    changed=np.any(abs(d)>1.e-12,axis=(0,2,3))
    ok=admissible(d).all(0)
    harm=(d[:,:,:,1:]>EPS).any((0,2,3))
    pct=(real[:,:,:,1:]>1.05*real[:,:1,:,1:]+EPS).any((0,2,3))
    return dict(ok=ok,changed=changed,harm=harm,harm5=pct,gain=-d[:,:,:,0].mean(0))

def score_real(d,sim,snap,past,e,eta,actions):
    # At fixed decision state use two integration densities for the executed continuation.
    data=[]
    old=sim.sub
    for sub in (2,4):
        sim.sub=sub
        row=[]
        for u in actions:
            v,_,_=issue(d,sim,snap,e,eta,u,full=False)
            row.append(costs(d,v,past))
        data.append(row)
    sim.sub=old
    return np.stack(data)
