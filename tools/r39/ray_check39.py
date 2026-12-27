"""Independent checks of finite-ray intervals, objective direction and coverage filter."""
from base39 import *
import torch as t
import rays39 as alg
from ray_data39 import BASE


def exact(x):
    extra=x[...,6]**2,x[...,5]**2
    indicators=[abs(x[...,6]).max(-1),np.sqrt(extra[0].mean(-1)),abs(x[...,5]).max(-1),np.sqrt(extra[1].mean(-1))]
    for j in (7,9):
        indicators.extend([abs(x[...,j]).max(-1),np.sqrt(x[...,j+1].mean(-1))])
    return np.stack(indicators,-1)


def levels(x):
    return np.stack([x[...,6],x[...,5],x[...,7],x[...,9],np.sqrt(x[...,8]),np.sqrt(x[...,10])],-1)


def valid(y,bound,vel,alpha):
    q=y+vel*alpha[...,None,None]
    peak=abs(q[...,:4]).max(-2)
    power=(q[...,[0,1,4,5]]**2).mean(-2)
    return np.all(np.concatenate([peak,power],-1)<=bound+1.e-13,axis=-1)


def proof():
    t.set_num_threads(1)
    rng=np.random.default_rng(3908008)
    statistics=[]
    for h in (8,12,16,20):
        n=16
        x=rng.standard_normal((n,10,7,h,11)).astype("f")
        x[...,7:]=abs(x[...,7:])
        x[:,1]=x[:,0]
        x[:,:,:,0]=x[:,:1,:,0]
        x[0]=x[0,:1]
        x[1,:,0,:,5:]=0.
        # Add responses with feasible slopes so the intersection is non-trivial.
        for j in range(2,10):
            x[2:7,j,:,:,5:]=x[2:7,0,:,:,5:]*(.90 if j%2==0 else 1.1)
            x[2:7,j,:,0,5:]=x[2:7,0,:,0,5:]
        before=t.tensor(rng.uniform(-.0294,.0294,(n,h)),dtype=t.float32)
        before[0]=.0294
        basis=alg.search.basis(h,1,before)
        weights=t.tensor(rng.dirichlet(np.ones(6),n),dtype=t.float32)
        goal=t.zeros((n,h))
        inp=t.from_numpy(x)
        plain,meta=alg.proposal("ray",inp,weights,goal,before,basis,True)
        robust,more=alg.proposal("robust",inp,weights,goal,before,basis,True)
        free,tracking=alg.proposal("free",inp,weights,goal,before,basis,True)
        assert t.all(more["limit"]<=meta["limit"]) and t.all(meta["limit"]<=tracking["limit"])
        assert not meta["change"][0].count_nonzero()
        design=meta["ray"].numpy()
        truth=levels(x[:,:,0].astype("d"))
        b=truth[:,:1]
        peak=abs(b[...,:4]).max(-2)
        power=(b[...,[0,1,4,5]]**2).mean(-2)
        bound=np.concatenate([peak,power],-1)
        s=.5*(truth[:,2::2]-truth[:,3::2])
        change=np.einsum('lk,bkts->blts',design,s)
        alpha=meta["limit"].numpy()
        assert valid(b,bound,change,alpha).all()
        # Enumerate the physical inequalities without using the analytic ratio.
        lo,hi=np.zeros_like(alpha),np.full_like(alpha,2.)
        shift=design@basis.double().numpy()
        for _ in range(34):
            trial=(lo+hi)/2.
            a=valid(b,bound,change,trial)
            command=before.numpy()[:,None]+shift*trial[...,None]
            a&=(abs(command).max(-1)<=float(np.float32(.0294))+1.e-14)
            lo=np.where(a,trial,lo)
            hi=np.where(a,hi,trial)
        worst=np.max(abs(lo-alpha))
        assert worst<2.e-5,worst
        z=x[:,:,0,:,4].astype("d")
        d=design@(.5*(z[:,2::2]-z[:,3::2]))
        new=z[:,:1]+meta["dist"].numpy()[...,None]*d
        expected=(z[:,:1]**2).sum(2)-(new**2).sum(2)
        np.testing.assert_allclose(expected,meta["change"].numpy(),rtol=0.,atol=1.e-11)
        stack=t.stack([alg.cap(inp[:,:,w],meta["ray"])for w in range(1,7)],-1)
        enough=stack>=more["limit"][...,None]-1.e-10
        kept=(enough*weights[:,None]).sum(-1)
        assert kept.min()>=.8-1.e-6
        statistics.append(dict(horizon=h,rays=alpha.size,positive=int((alpha>1.e-7).sum()),
          bisection_max=float(worst),objective_max=float(abs(expected-meta["change"].numpy()).max()),
          minimum_mass=float(kept.min())))
        print(statistics[-1],flush=True)
    cov=t.tensor([[[2.,1.,1.,.5,.5,0.]]],dtype=t.float64)
    w=t.tensor([[.2,.3,.3,.1,.1,0.]],dtype=t.float64)
    assert alg.posterior(cov,w).item()==1.
    w[0,4]+=1.e-10
    assert alg.posterior(cov,w).item()==.5
    w[0,4]-=2.e-10
    assert alg.posterior(cov,w).item()==1.
    # Directly enumerate all attainable limits on randomized, tied and sparse supports.
    bounds=t.from_numpy(rng.integers(0,9,(41,256,6)).astype(float)/4.)
    mass=t.from_numpy(rng.integers(0,10,(41,6)).astype(float))
    mass[:,0]+=1.
    covered=(bounds[...,None,:]>=bounds[...,None]).double()
    ok=5.*(covered*mass[:,None,None]).sum(-1)>=4.*mass.sum(-1)[:,None,None]
    ref=t.where(ok,bounds,0.).amax(2)
    assert t.equal(ref,alg.posterior(bounds,mass))
    z=t.zeros(1,2,3)
    assert t.isinf(alg.maximum(z,z)).all() and t.isinf(alg.energy(z,z)).all()
    return statistics


if __name__=="__main__":
    write(BASE/"proof.json",dict(rows=proof(),source=signed(__file__,alg.__file__)))
