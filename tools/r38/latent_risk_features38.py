"""Action-conditioned physical features and held-input counterfactual labels for policy fitting."""
import sys
import time
import numpy as np
import torch as t
from core38 import D,SEEDS,SRC,SPEC,sha,read,write,signed,save,load,checked,raw,physical
from latent_risk_data38 import ROOT,FIT,CAL,REVIEW,split
import latent_planner38 as planner
import closed38 as sim
import episode38 as ep

CORE=10
WIDTH=71


def extract(snap,panel,incumbent,ref,lag):
    plans,gain,sample,w,grid,gw,path=panel
    assert t.equal(w,gw) and path.shape[2]==6
    n,k,h=plans.shape
    effect=t.cat([gain[...,None],10.*sample,10.*grid],-1)
    mean=(effect*w[:,None,:,None]).sum(2)
    timer=plans.new_full((n,k,1),h/20.)
    headline=t.cat((mean, timer),-1)
    # Shared changes of mean action effects, with and without joint mechanism-specific evidence.
    centered=effect-mean[:,:,None,:]
    deviation=(centered.square()*w[:,None,:,None]).sum(2).clamp_min(0.).sqrt()
    fraction=((effect>0.).float()*w[:,None,:,None]).sum(2)
    danger=effect.clone()
    danger[...,0]*=-1.
    largest=t.where(w[:,None,:,None]>.01,danger,-t.inf).amax(2)
    raw=plans-incumbent[:,None]
    u=path[...,0]
    diff=u-u[:,:1]
    target=planner.tensor(ref)
    errors=path[...,4]-target[:,None,None]
    metrics=t.stack([1000.*errors.square().mean(-1).sqrt(),
        abs(path[...,6]).amax(-1),abs(path[...,5]).amax(-1),
        path[...,7].amax(-1),path[...,9].amax(-1)],-1)
    base=(metrics[:,0]*w[...,None]).sum(1)
    p,z,_=snap.state
    j=z[...,8]
    ext=z[...,23]
    mu=lambda x:(x*w).sum(1)
    sg=lambda x:mu((x-mu(x)[:,None]).square()).sqrt()
    ctx=t.stack((p.max(1).values,-mu(p.clamp_min(1.e-12).log()),mu(100*j),sg(100*j),
                 mu(10*ext),sg(10*ext),mu(10*abs(ext)),mu(z[...,14])/10.,sg(z[...,14])/10.,
                 mu(z[...,15])/6.,sg(z[...,15])/6.,mu(abs(z[...,3])),mu(z[...,6]),
                 mu(z[...,7]),mu(z[...,9])*.01,mu(z[...,10])*100.),-1)
    common=t.cat([base,ctx],1)[:,None,:].expand(-1,k,-1)
    avg=lambda x:(x*w[:,None]).sum(2)
    at=lag
    motion=t.stack((abs(raw).amax(-1),raw.mean(-1),raw.square().mean(-1).sqrt(),
                    raw[:,:,at],raw[:,:,-1],abs(plans).amax(-1),avg(diff.abs().amax(-1)),
                    avg(diff.mean(-1)),avg(diff[:,:, :,at]),avg(diff.square().mean(-1).sqrt()),
                    avg(abs(u).amax(-1)),avg((abs(u)>.149).float().mean(-1)),
                    plans.new_full((n,k),lag/4.)),-1)
    f=t.cat([headline,deviation,fraction,largest,common,motion],2)
    assert f.shape==(n,k,WIDTH) and t.isfinite(f).all()
    return f


def view(tag):
    v=planner.old.visible(tag)
    h=checked(tag,"teacher",("x","z","noise","past"))
    return v,h


def subset(x,idx):
    return {k:v[idx]for k,v in x.items()}


def signature():
    return dict(code=signed(__file__,SRC/"latent_risk_data38.py"),physical=planner.code(),
          parameters={str(s):planner.signature("belief",s)for s in SEEDS},data=sha(ROOT/"data.json"))


def indices(tag,seed):
    return np.flatnonzero(np.repeat(split(tag)==seed,2))


@t.inference_mode()
def collect(tag,net,seed,lag,v,h,pilot=False):
    assert tag in FIT or (pilot and tag=="pilot_shift")
    n=len(v["cmd"])
    blocks=[]
    menus=[]
    def solve(name,net,cmd,packet,fit,target,incumbent,lag,rule,check=False):
        snap=planner.Snapshot("belief",net,cmd,packet,fit)
        panel=planner.features(snap,target,incumbent,lag,"mean_dir","native",check)
        f=extract(snap,panel,planner.tensor(incumbent),target,lag)
        blocks.append(f.cpu().numpy())
        menus.append(panel[0].cpu().numpy())
        return planner.decision(panel)
    trial=ep.episode(tag,"belief",net,lag,("mean_dir","native"),v,h,solve,check=pilot)
    if pilot:
        native=ep.episode(tag,"belief",net,lag,("mean_dir","native"),v,h,planner.solve)
        np.testing.assert_array_equal(native["trace"],trial["trace"])
        np.testing.assert_array_equal(blocks[0][::2],blocks[0][1::2])
    key=ROOT/f"source_{tag}_{seed}_{lag}.npz"
    record=dict(trace=trial["trace"],plans=trial["plans"],choices=trial["decision"][...,0],
                feature=np.stack(blocks,1))
    for i,plan in enumerate(menus):
        record[f"proposal{i}"]=plan
    if not pilot:
        save(key,**record)
        before=sha(key)
        record=load(key)
    # No candidate label is evaluated until all four policy decisions have been made.
    target=v["ref"][:,:sim.T].astype("d")
    labels=[]
    for i,cut in enumerate(ep.REQUEST):
        candidates=np.repeat(record["plans"][:,i:i+1],17,1)
        candidates[:,:,cut:]=record[f"proposal{i}"]
        trajectory=sim.advance(tag,sim.begin(v,h),target,h["z"],h["noise"][:,:sim.T],
                         np.concatenate([np.zeros_like(candidates[:,:1]),candidates],1))[0]
        np.testing.assert_array_equal(trajectory[:,1:,:cut+lag],
                     np.broadcast_to(record["trace"][:,None,:cut+lag],trajectory[:,1:,:cut+lag].shape))
        if i==3:
            actual=trajectory[np.arange(n),1+record["choices"][:,i].astype(int)]
            np.testing.assert_array_equal(actual,record["trace"])
        cost=sim.costs(trajectory,target,h["past"])
        local=(cost[:,1:,1:]-cost[:,1:2,1:]>sim.EPS).any(-1)
        original=(cost[:,1:,1:]-cost[:,:1,1:]>sim.EPS).any(-1)
        assert not local[:,0].any()
        labels.append(np.stack((local,original),2))
    truth=np.stack(labels,1)
    assert truth.shape==(n,4,17,2)
    if not pilot:
        assert sha(key)==before
        f=ROOT/f"target_{tag}_{seed}_{lag}.npz"
        save(f,labels=truth)
        return dict(source=before,truth=sha(f),histories=n,per_cut=17)
    return truth


def run(pilot):
    planner.npred.setup()
    if pilot:
        tag="pilot_shift"
        v,h=view(tag)
        net=planner.make("belief",6101)
        tests=[]
        for lag in (4,1):
            y=collect(tag,net,6101,lag,subset(v,slice(0,8)),subset(h,slice(0,8)),True)
            tests.append(y.shape)
        write(ROOT/"probe.json",dict(shape=tests,version=signature()))
        print("probe",tests)
        return
    stamp=signature()
    assert stamp==read(ROOT/"probe.json")["version"]
    data={}
    for tag in FIT:
        v,h=view(tag)
        for seed in SEEDS:
            net=planner.make("belief",seed)
            take=indices(tag,seed)
            for lag in (4,1):
                start=time.monotonic()
                data[f"{tag}_{seed}_{lag}"]=collect(tag,net,seed,lag,subset(v,take),subset(h,take))
                print(tag,seed,lag,len(take),round(time.monotonic()-start,1),flush=True)
    assert sum(b["histories"]for b in data.values())==8192 and stamp==signature()
    write(ROOT/"fit_data.json",dict(version=stamp,files=data))


if __name__=="__main__":
    assert sys.argv[1] in ("pilot","generate")
    run(sys.argv[1]=="pilot")
