"""Value of one future observation batch for two mechanisms and a finite policy set."""
from math import log
import numpy as np
from scipy.special import ndtr, expit


def frontier(e,f):
    """Return switch increments in E utility and F opportunity loss, in order of belief."""
    # Traverse the Pareto boundary from the F-best side, preferring larger E on ties.
    lines=sorted(zip(f,e,strict=True),reverse=True)
    stack=[]
    for y,x in lines:
        if stack and x<=stack[-1][1]:
            continue
        while stack:
            jump=x-stack[-1][1]
            loss=stack[-1][0]-y
            # Comparing log-odds avoids crossing points rounded to 0 or 1.
            assert jump>0 and loss>0
            switch=log(loss)-log(jump)
            if switch>stack[-1][2]:
                break
            stack.pop()
        if stack:
            stack.append((y,x,switch,jump,loss))
        else:
            stack.append((y,x,-np.inf,0.,0.))
    return [(h[3],h[4])for h in stack[1:]]


def expected(u,r,d):
    """u (..., 2, K) holds utilities under E,F. r,d broadcast over leading axes."""
    u=np.asarray(u,'d')
    shape=u.shape[:-2]
    assert u.shape[-2]==2 and u.shape[-1]>0
    r,d=(np.broadcast_to(np.asarray(v,'d'),shape).reshape(-1)for v in (r,d))
    assert np.isfinite(u).all() and np.isfinite(d).all() and (d>=0.).all()
    assert ((r>=0.)&(r<=1.)).all()
    e,f=u.reshape(-1,2,u.shape[-1]).transpose(1,0,2)
    common=(r[:,None]*e+(1.-r[:,None])*f).max(1)
    full=r*e.max(1)+(1.-r)*f.max(1)
    value=np.zeros_like(r)
    slope=np.zeros_like(r)
    cuts=np.zeros(len(r),'i')
    indexes=[]
    gains=[]
    losses=[]
    for j in range(len(r)):
        changes=frontier(e[j].tolist(),f[j].tolist())
        cuts[j]=len(changes)
        if 0.<r[j]<1.:
            for x,y in changes:
                indexes.append(j)
                gains.append(x)
                losses.append(y)
    if indexes:
        ix=np.array(indexes)
        a=r[ix]*np.array(gains)
        b=(1.-r[ix])*np.array(losses)
        low,high=np.minimum(a,b),np.maximum(a,b)
        gaps=np.log(high)-np.log(low)
        z=d[ix]
        offset=np.where(gaps==0.,0.,np.inf)
        np.divide(gaps,z,out=offset,where=z>0.)
        # Use the smaller of the two weights and the corresponding Gaussian tails.
        # Each term is c*[E(q-t)+ -(r-t)+]. At d=0 slope is a right derivative.
        g=low*ndtr(.5*z-offset)-high*ndtr(-.5*z-offset)
        dg=low*np.exp(-.5*(.5*z-offset)**2)/np.sqrt(2.*np.pi)
        assert (g>=-1.e-12*(1.+high)).all()
        np.add.at(value,ix,np.maximum(0.,g))
        np.add.at(slope,ix,dg)
    assert (common+value<=full+1.e-10*(1.+abs(full))).all()
    return {key:y.reshape(shape)for key,y in dict(common=common,full=full,information=value,
        prior_value=common+value,derivative=slope,switches=cuts).items()}


def update(prior,likelihood_ratio_log):
    prior,lr=np.broadcast_arrays(np.asarray(prior,'d'),np.asarray(likelihood_ratio_log,'d'))
    assert np.isfinite(lr).all() and ((prior>=0.)&(prior<=1.)).all()
    with np.errstate(divide="ignore"):
        p=expit(np.log(prior)-np.log1p(-prior)+lr)
    return np.where(lr==0.,prior,p)


def choose(u,mass):
    """One action index independent of the hidden mechanism. Lowest index wins ties."""
    x=np.asarray(u,'d')
    p=np.asarray(mass,'d')[...,None]
    assert x.shape[-2]==2 and ((p>=0.)&(p<=1.)).all()
    value=p*x[...,0,:]+(1.-p)*x[...,1,:]
    return value.argmax(-1)
