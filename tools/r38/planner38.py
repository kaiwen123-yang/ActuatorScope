"""Planner side. Only legal histories and committed offsets enter here."""
import numpy as np
import torch as t
import sys
from core38 import D, SEEDS, checked, signed, sha, read, save, write
from base37 import SCALE
import model38 as model
import predict38 as frozen
import mpc37 as ctrl
import feedback37 as fb
import bank37 as bank
import interval37 as interval
import cadence37 as cadence
import fresh_predict37 as old
import joint37
from closed38 import T, EPS, static_menu

RULES = ("mean","reserve","strict")
METHODS = {**frozen.MODELS,"hot":(0,), "weighted":SEEDS, "blind":SEEDS}
PANEL = ("joint","gru","hot")
MAIN = ("plain","direct","gru","equal","full","hot","weighted")


class NoCorrection:
    separate = True

    def advance_worlds(self,state,u,reference):
        return state,reference


class Bare(old.Composed):
    def simulator(self):
        return NoCorrection()


def make(name,seed):
    name = {"weighted":"full","hot":"cloud","blind":"joint"}.get(name,name)
    return frozen.network(name,seed)


def signature(name,seed):
    name = {"weighted":"full","hot":"cloud","blind":"joint"}.get(name,name)
    return dict(**frozen.signature(name,seed),control=signed(__file__,ctrl.__file__,interval.__file__,
                                                            joint37.__file__,cadence.__file__))


def visible(tag,n=None):
    x = checked(tag,fields=("cmd","packet","ref"))
    fit = checked(tag,"physics",("fit_param","fit_normalized","fit_residual","fit_score"))
    return {k:v[:n] for k,v in {**x,**fit}.items()}


def snapshot(name,net,commands,packets,fit):
    cal = {k[4:]:v for k,v in fit.items()}
    if name in ("full","weighted"):
        group = old.Composed if name=="full" else Bare
        return group(net,dict(cmd=commands,packet=packets,**fit),slice(None))
    if name=="hot":
        b = cadence.partial(cal,commands,packets)
        obj = object.__new__(ctrl.Observer)
        obj.name,obj.model = "cloud",None
        obj.state = (bank.tensor(b["e"][:,:,16]),)
        obj.packet = bank.tensor(packets[:,-1])
        obj.xs,obj.ms,obj.delay = [bank.tensor(b[k])for k in ("xs","ms","delay")]
        return obj
    # No observed history after the current tick is used, even when recalculating
    # the exact state by replaying the causal recurrence from its initial fit.
    omitted = min(4,commands.shape[1]-160) if name=="blind" else 0
    m = commands.shape[1]-omitted
    u,r = commands[:,:m],packets[:,:m]
    refs = bank.observe(cal,u,r)
    obj = ctrl.Observer("joint" if name=="blind" else name,net,dict(**fit,**refs,cmd=u,packet=r),slice(None))
    if omitted:
        # B does not update from these packets. Issued commands and real low-level
        # feedback remain available. Same committed actions and time as joint.
        for j in range(m,commands.shape[1]):
            sent = bank.tensor(commands[:,j:j+1]).expand(-1,8)
            obj.state,obj.xs,obj.delay,_ = fb.one_step("joint",net,obj.state,obj.xs,obj.ms,obj.delay,sent,obj.scale)
        obj.packet = bank.tensor(packets[:,-1])
    return obj


def summary(path,target):
    q,tau,i = path[...,4],path[...,5],path[...,6]
    rms = lambda v: v.square().mean(-1).clamp_min(1.e-18).sqrt()
    return t.stack([1000.*rms(q-target[:,None,None]),i.abs().amax(-1),rms(i),
                    tau.abs().amax(-1),rms(tau)],-1)


def dense(obj,path,mass):
    """Per-model grid loads. Max over clock of a paired change with identical prefix."""
    n,k,g,h,_ = path.shape
    if g==16:
        sig = path.unflatten(2,(2,8)).transpose(1,2).flatten(0,1)
        xs,ms = obj.xs.flatten(0,1),obj.ms.flatten(0,1)
        delay = fb.tiles(obj.delay,2)
    else:
        sig,xs,ms,delay = path,obj.xs,obj.ms,obj.delay
    u = sig[...,0].transpose(2,3).expand(-1,-1,-1,8).contiguous()
    physical,_ = bank.roll(xs,ms,delay,u)
    raw = sig[...,5:7].transpose(2,3)
    if g==1:
        # Single-output forecasts are expanded only for physical phase integration.
        weights = obj.model.weights(obj.state) if obj.name=="equal" else obj.state[-1]
        assert weights.shape==(n,8)
        mean = (physical[...,4:6]*weights[:,None,None,:,None]).sum(3,keepdim=True)
        correction = (raw-mean).expand_as(physical[...,4:6])
    else:
        weights = mass
        correction = raw-physical[...,4:6]
    values = interval.quadrature(xs,ms,delay,u,correction,7,4)
    d = (values-values[:,:1]).amax(3)
    if g==16:
        d = d.unflatten(0,(n,2)).transpose(1,2).flatten(2,3)
    return d,weights


def reduce_burden(changes,weight,rule):
    if rule=="strict":
        return t.where(weight[:,None,:,None]>0,changes,-t.inf).amax(2)
    if rule=="reserve":
        changes = changes+.8*(-changes).relu()
    return (changes*weight[:,None,:,None]).sum(2)


def select(gain,cost,w,grid,gw,rule):
    assert rule in RULES
    value = (gain*w[:,None]).sum(2)
    if rule=="strict":
        value = t.where(w[:,None]>0,gain,t.inf).amin(2)
    elif rule=="reserve":
        value = value-.8*((-gain).relu()*w[:,None]).sum(2)
    pressure = t.maximum(reduce_burden(cost,w,rule),reduce_burden(grid,gw,rule))
    selected,rank = ctrl.choose(t.cat([value[...,None],pressure],-1))
    return selected,rank,value,pressure


@t.inference_mode()
def solve(name,net,commands,received,fit,target,incumbent,lag,rule,check=False):
    n,h = target.shape
    assert target.shape==incumbent.shape and h>lag
    obj = snapshot(name,net,commands,received,fit)
    refs = bank.tensor(target)
    options = static_menu(target,incumbent,lag)
    path,mass = obj.preview(refs,bank.tensor(options))
    assert path.shape[:2]==(n,17) and path.shape[-2:]==(h,7)
    assert mass.shape==(n,path.size(2))
    if check:
        t.testing.assert_close(mass.sum(1),t.ones_like(mass[:,0]),atol=3.e-6,rtol=0.)
        assert mass.min()>=0 and t.isfinite(path).all()
        if lag:
            t.testing.assert_close(path[:,:,:,:lag],path[:,:1,:,:lag].expand(-1,17,-1,-1,-1),atol=2e-5,rtol=1e-6)
    y = summary(path,refs)
    gain = y[:,:1,:,0]-y[...,0]
    burden = y[...,1:]-y[:,:1,:,1:]
    grid,gw = dense(obj,path,mass)
    k,rank,amount,pressure = select(gain,burden,mass,grid,gw,rule)
    if check:
        # Eligibility for the fixed-menu comparisons is nested by construction.
        ids = [t.isfinite(select(gain,burden,mass,grid,gw,r)[1]) for r in RULES]
        assert not (ids[2]&~ids[1]).any() and not (ids[1]&~ids[0]).any()
        if name not in ("hot","weighted"):
            original = obj.burden(path) if isinstance(obj,joint37.TwoClocks) else interval.burdens(obj,path,mass)
            t.testing.assert_close(original,reduce_burden(grid,gw,"mean"),atol=1.e-5,rtol=1.e-5)
        previous = (gain*mass[:,None]).sum(2)
        t.testing.assert_close(previous,ctrl.candidate_scores(path,mass,refs)[0][...,0],atol=2.e-5,rtol=1.e-5)
    rows = t.arange(n,device=k.device)
    pred = (gain*mass[:,None]).sum(2)
    burden_mu = t.maximum(reduce_burden(burden,mass,"mean"),reduce_burden(grid,gw,"mean"))
    delta = t.cat([pred[...,None],burden_mu],-1)
    info = t.cat([k[:,None],t.isfinite(rank).sum(1,keepdim=True)-1,amount[rows,k,None],
                  pressure[rows,k],delta[rows,k],mass.max(1).values[:,None]],1)
    assert t.isfinite(info).all() and (pressure[rows,k]<=EPS+1e-8).all()
    idx = k.cpu().numpy()
    plan = options[np.arange(n),idx]
    assert np.array_equal(plan[:,:lag],incumbent[:,:lag])
    return plan,info.cpu().numpy(),delta.cpu().numpy()
