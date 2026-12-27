"""Closed-form allowable interval along a finite set of directions in a trajectory secant model."""
from base39 import *
from scipy.stats import qmc
from functools import lru_cache
import torch as t
import online39 as stream
from online39 import core,search,tensor,Stream
from choices39 import invariant

SEARCH=("mean_dir","free","ray","robust")
SIGNALS=("sample_i","sample_s","grid_i","grid_s")


@lru_cache(None)
def directions(device):
    x=qmc.Sobol(4,scramble=True,seed=3908155).random_base2(7)*2.-1.
    x=x/np.max(abs(x),axis=1,keepdims=True)
    a=np.vstack([x,-x])
    assert np.unique(a,axis=0).shape==(256,4)
    return t.as_tensor(a,dtype=t.float64,device=device)


def slope(signal,design):
    return design@((signal[:,2::2]-signal[:,3::2])*.5)


def maximum(y,d):
    # Includes both polarities. A coordinate with zero directional derivative does not bind.
    peak=y.abs().amax(-1,keepdim=True)
    dist=peak-y*d.sign()
    return t.where(d!=0.,dist.clamp_min(0.)/d.abs().clamp_min(1.e-300),t.inf).amin(-1)


def energy(y,d):
    q=(d*d).sum(-1)
    return t.where(q>0.,(-2.*(y*d).sum(-1)/q.clamp_min(1.e-300)).clamp_min(0.),t.inf)


def cap(path,design):
    bound=t.full((len(path),len(design)),2.,device=path.device,dtype=t.float64)
    for i in (6,5):
        y=path[...,i].double()
        d=slope(y,design)
        bound=t.minimum(bound,maximum(y[:,:1],d))
        bound=t.minimum(bound,energy(y[:,:1],d))
    for j in (7,9):
        y=path[...,j].double()
        bound=t.minimum(bound,maximum(y[:,:1],slope(y,design)))
        rms=path[...,j+1].double().clamp_min(0.).sqrt()
        bound=t.minimum(bound,energy(rms[:,:1],slope(rms,design)))
    return bound


def allow(before,basis,design):
    du=design@basis.double()
    bound=float(np.float32(.0294))
    free=bound-before.double()[:,None]*du.sign()
    return t.where(du!=0.,free.clamp_min(0.)/du.abs().clamp_min(1.e-300),t.inf).amin(-1).clamp_max(2.)


def posterior(limits,weights):
    # Longest step accepted by at least 80% of the scenario mass. Nominal bound enforced separately.
    levels,index=t.sort(limits,dim=-1,descending=True,stable=True)
    mass=weights[:,None].double().expand_as(limits).gather(2,index)
    # Compare accepted mass with 4 times the remaining mass, accumulated separately.
    # This avoids the total-mass rounding error on the tested 4:1 boundary.
    excluded=mass.flip(-1).cumsum(2).flip(-1)
    below=t.cat((excluded[:,:,1:],t.zeros_like(mass[:,:,:1])),2)
    rank=(mass.cumsum(2)>=4.*below).to(t.int32).argmax(2,keepdim=True)
    return levels.gather(2,rank).squeeze(2)


def proposal(kind,left,prob,goal,before,basis,debug=False):
    assert kind in ("free","ray","robust")and left.shape[1]==10 and left.size(-1)==11
    ray=directions(left.device)
    q=left[:,:,0,:,4].double()
    y=q[:,:1]-goal.double()[:,None]
    d=slope(q,ray)
    product=(y*d).sum(-1)
    quadratic=d.square().sum(-1)
    alpha=t.where(quadratic>0.,(-product/quadratic.clamp_min(1.e-300)).clamp_min(0.),0.)
    limit=allow(before,basis,ray)
    if kind!="free":
        limit=t.minimum(limit,cap(left[:,:,0],ray))
    if kind=="robust":
        assert left.size(2)==7 and prob.size(1)==6
        world=left[:,:,1:].transpose(1,2).flatten(0,1)
        options=cap(world,ray).unflatten(0,(len(prob),6)).transpose(1,2)
        limit=t.minimum(limit,posterior(options,prob))
    dist=t.minimum(alpha,limit)
    change=-dist*(2.*product+dist*quadratic)
    winners=t.argsort(change,dim=1,descending=True,stable=True)[:,:3]
    length=dist.gather(1,winners)
    coeff=length[...,None]*ray[winners]
    plus=coeff@basis.double()
    raw=t.cat([plus,.65*plus[:,:1]],1)
    answer=search.correct(before,raw.float(),1)
    if debug:
        assert change.min()>=-1.e-11 and t.isfinite(raw).all()and answer.abs().max()<=.029401
        assert (answer[:,:,0]==before[:,:1]).all()
        exact=before[:,None].double()+raw
        assert abs(exact).max()<=.029401 and (exact-answer.double()).abs().max()<5.e-8
        return answer,dict(ray=ray,coeff=coeff,limit=limit,change=change,dist=dist,winners=winners)
    return answer


def second(kind,left,mass,raw_p,goal,before,b):
    old=search.second("mean_dir",left[:,:,:mass.size(1)],mass,goal,before,b,1)
    if kind=="mean_dir":
        return old
    assert mass.size(1)==1
    values=proposal(kind,left,raw_p,goal,before,b)
    return t.cat([old[:,2:4],old[:,5:6],values],1)


class Controller(Stream):
    def __init__(self,m,model,search_mode):
        super().__init__(m,model)
        self.search=search_mode

    def panel(self,goal,active,code,heads=None,check=False):
        assert code in ("native","strict15")
        ref,before=tensor(goal),tensor(active)
        basis=search.basis(ref.size(1),1,before)
        first=search.first(before,basis,1)
        left,p,memo=self.preview(ref,first)
        prior_p=self.state[0] if self.search=="robust" else None
        extra=second(self.search,left,p,prior_p,ref,before,basis)
        right,q,_=self.preview(ref,extra,memo)
        plans=t.cat([first,extra],1)
        path=t.cat([left,right],1)
        assert path.size(-1)==11 and p.size(1)==1
        if check:
            assert t.equal(p,q)
            invariant(path)
            assert path.size(1)==plans.size(1)==17 and (plans[:,:,0]==before[:,:1]).all()
        d=core.changes(core.metrics(path[:,:,0],ref))
        if code=="strict15":
            nominal,logits,_=self.model.assess(self.state,path,ref,plans)
            chance=logits[...,0].sigmoid()
            if check:
                t.testing.assert_close(d,nominal,rtol=0.,atol=2.e-6)
        else:
            chance=t.zeros_like(d[...,0])
        return plans,d,chance
