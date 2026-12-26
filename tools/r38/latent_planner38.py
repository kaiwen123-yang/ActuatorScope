"""One causal snapshot per decision, independent virtual sensors per branch and per law."""
import numpy as np
import torch as t
from core38 import D,SEEDS,sha,read,signed,save,write,load,SRC,checked
from latent_data38 import N
import latent_predict38 as npred
import planner38 as old
import direction38 as direction
import closed38 as sim
import episode38 as episode
import laws37
from latent_observer38 import METHODS
from latent_predict38 import FRESH

ALL=("belief","point","nodiff","neural","history","signals","collapse","map","blind4",
     "zeroext","joint","gru","equal","full","hot","weighted")
DIRECTIONAL=("belief","point","nodiff","neural","joint","gru","hot")
DENSE=("belief","point","nodiff","history","blind4","collapse","joint","gru","equal","full","hot","weighted")
MODELS={m:SEEDS if m in FRESH else old.METHODS[m]for m in ALL}
STANDARD=("fixed","mean_dir")
EXTRA=("stencil","contrast")
tensor=npred.tensor


def variants(name):
    for lag in (4,1):
        for menu in STANDARD:
            yield lag,menu,"sample"
            if name in DENSE:
                yield lag,menu,"native"
        if name in DIRECTIONAL:
            for menu in EXTRA:
                yield lag,menu,"sample"


def make(name,seed):
    return npred.network(name,seed) if name in FRESH else old.make(name,seed)


def signature(name,seed):
    return npred.signature(name,seed) if name in FRESH else old.signature(name,seed)


class Snapshot:
    def __init__(self,name,net,commands,packets,fit):
        self.name=name
        self.net=net
        if name in FRESH:
            cal={k[4:]:v for k,v in fit.items()}
            data=old.bank.observe(cal,commands,packets)
            self.state=npred.snapshot(name,net,commands,packets,data)
            self.previous=tensor(commands[:,-1])
            self.measured=tensor(packets[:,-1])
        else:
            self.old=old.snapshot(name,net,commands,packets,fit)

    def query(self,goal,choices):
        if self.name in FRESH:
            k=choices.size(1)
            coeff=laws37.config((laws37.CONTINUE,)*k,goal.device)
            mass,path=self.net.control(*self.state,self.previous,self.measured,goal,choices,coeff)
            return path,mass
        return self.old.preview(goal,choices)

    def grid(self,path,mass):
        if self.name in FRESH:
            assert path.size(-1)==11
            peak_i,square_i,peak_s,square_s=path[...,7:].unbind(-1)
            rms=lambda v:v.mean(-1).clamp_min(0.).sqrt()
            level=t.stack([peak_i.amax(-1),rms(square_i),peak_s.amax(-1),rms(square_s)],-1)
            return level-level[:,:1],mass
        return old.dense(self.old,path,mass)


def candidate(snap,target,incumbent,lag,menu,check=False):
    goal=tensor(target)
    if menu=="fixed":
        plans=tensor(sim.static_menu(target,incumbent,lag))
        path,mass=snap.query(goal,plans)
    else:
        assert menu in ("mean_dir",*EXTRA)
        before=tensor(incumbent)
        basis=direction.basis(goal.size(1),lag,before)
        prefix=direction.first(before,basis,lag)
        left,mass=snap.query(goal,prefix)
        suffix=direction.second(menu,left,mass,goal,before,basis,lag)
        right,weight=snap.query(goal,suffix)
        path=t.cat((left,right),1)
        plans=t.cat((prefix,suffix),1)
        if check:
            t.testing.assert_close(weight,mass,atol=2.e-6,rtol=0.)
    if check:
        assert path.size(1)==plans.size(1)==17 and path.size(-2)==goal.size(-1)
        assert float(plans.abs().max())<=.029401
        t.testing.assert_close(mass.sum(1),t.ones_like(mass[:,0]),atol=3.e-6,rtol=0.)
        assert mass.min()>=0. and t.isfinite(path).all()
        t.testing.assert_close(path[:,:,:,:lag],path[:,:1,:,:lag].expand(-1,17,-1,-1,-1),
                               atol=2.e-5,rtol=2.e-5)
        t.testing.assert_close(plans[:,:,:lag],tensor(incumbent)[:,None,:lag].expand(-1,17,-1),atol=0.,rtol=0.)
    return path,plans,mass,goal


def features(snap,target,incumbent,lag,menu,layer,check=False):
    assert layer in ("sample","native")
    if layer=="native":
        assert snap.name in DENSE
    path,plans,w,ref=candidate(snap,target,incumbent,lag,menu,check)
    value=old.summary(path,ref)
    gain=value[:,:1,:,0]-value[...,0]
    burden=value[...,1:]-value[:,:1,:,1:]
    if layer=="native":
        dense,gw=snap.grid(path,w)
    else:
        dense,gw=burden,w
    return plans,gain,burden,w,dense,gw,path


def decision(panel,rule="mean",allow=None):
    plans,gain,burden,w,dense,gw,path=panel
    chosen,rank,benefit,pressure=old.select(gain,burden,w,dense,gw,rule)
    if allow is not None:
        assert allow.shape==rank.shape
        rank=t.where(allow,rank,-t.inf)
        rank[:,0]=0.
        chosen=rank.argmax(1)
    rows=t.arange(len(rank),device=chosen.device)
    delta=t.cat([benefit[...,None],pressure],-1)
    info=t.cat((chosen[:,None],t.isfinite(rank).sum(1,keepdim=True)-1,benefit[rows,chosen,None],
                pressure[rows,chosen],delta[rows,chosen],w.max(1).values[:,None]),1)
    assert t.isfinite(info).all() and (pressure[rows,chosen]<=sim.EPS+1.e-8).all()
    return plans[rows,chosen].cpu().numpy(),info.cpu().numpy(),delta.cpu().numpy()


@t.inference_mode()
def solve(name,net,commands,packets,fit,target,incumbent,lag,rule,check=False):
    menu,layer=rule
    snap=Snapshot(name,net,commands,packets,fit)
    return decision(features(snap,target,incumbent,lag,menu,layer,check))


def code():
    return signed(__file__,episode.__file__,old.__file__,direction.__file__,sim.__file__,sim.sim.__file__,
        npred.__file__,npred.ob.__file__,npred.dyn.__file__,laws37.__file__,SRC/"latent38.cu",
        SRC/"latent_blind38.cu",SRC/"latent_data38.py",SRC/"core38.py")


@t.inference_mode()
def pilot():
    npred.setup()
    tag="pilot_shift"
    v=old.visible(tag,8)
    h={k:y[:8] for k,y in checked(tag,"teacher",("z","x","past","noise")).items()}
    fit={k:x for k,x in v.items()if k.startswith("fit_")}
    report={}
    for name in ALL:
        t.manual_seed(6101)
        net=npred.ob.Observer(npred.actual_name(name)).eval().cuda() if name in FRESH else make(name,MODELS[name][0])
        stats={}
        s=Snapshot(name,net,v["cmd"],v["packet"],fit)
        for lag,menu,layer in variants(name):
            target=v["ref"][:,:sim.T]
            options=features(s,target,np.zeros_like(target),lag,menu,layer,True)
            u,rec,offers=decision(options)
            np.testing.assert_allclose(u[::2],u[1::2],rtol=0.,atol=1.e-6)
            np.testing.assert_allclose(offers[::2],offers[1::2],atol=2.e-5,rtol=2.e-5)
            stats[f"{lag}_{menu}_{layer}"]=len(rec)
        rule=("fixed","native" if name in DENSE else "sample")
        trial=episode.episode(tag,name,net,4,rule,v,h,solve,True)
        ledger=episode.replay(tag,trial,v,h,4)
        if name not in FRESH:
            base=episode.episode(tag,name,net,4,"mean",v,h)
            np.testing.assert_array_equal(base["trace"],trial["trace"])
        # Every branch at the identical pre-change request must be indistinguishable.
        report[name]=dict(cases=stats,replay_max=float(abs(ledger["total"]-ledger["marginal"].sum(1)).max()))
        print("passed",name,len(stats),flush=True)
    write(N/"control/pilot.json",dict(cases=report,sources=code()))


if __name__=="__main__":
    pilot()
