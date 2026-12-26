"""Diagnostic model swaps with identical learned mean-effect gate and fixed assigned seeds."""
import sys,time,fcntl
from collections import defaultdict
import numpy as np
import torch as t
from scipy.stats import t as student
from core38 import D,DOC,SEEDS,sha,signed,load,save,read,write
from firmware38 import X,TAGS,begin,advance,assignment
from firmware_control38 import rows,restrict,token
import latent_planner38 as p
import latent_risk_fit38 as risk
from closed38 import costs,EPS,COST_NAMES,export
from control_audit38 import recompute

CASES=tuple((tag,profile)for tag in TAGS for profile in ("base","both"))
MODELS=("belief","point","nodiff","history","signals","blind4","zeroext",
        "collapse","map","joint","gru","equal","full","hot","weighted")
METRICS=("gain_mrad","eligible_mrad","violate","harm","trigger")
R=X/"swap"
R.mkdir(exist_ok=True)


def seed_for(m,s):
    if m=="hot":
        return 0
    if m=="equal":
        return 5011+SEEDS.index(s)
    return s


def sign(m):
    return dict(program=sha(__file__),planner=p.code(),weights={str(s):p.signature(m,seed_for(m,s))for s in SEEDS},
              risk=sha(risk.ROOT/"fitted.json"),select=sha(risk.ROOT/"selected.json"),
              data=sha(X/"tables/inputs.json"),base=sha(X/"tables/firmware_policy.json"))


def filter_mean(panel,h,judges):
    plans,gain,sample,w,grid,gw,path=panel
    # The calibrated ten-input readout has exactly zero weights after its tenth input.
    n,k=plans.shape[:2]
    f=t.cat([(gain*w[:,None]).sum(2,keepdim=True),
            (10.*sample*w[:,None,:,None]).sum(2),
            (10.*grid*gw[:,None,:,None]).sum(2),
            gain.new_full((n,k,1),h/20.),gain.new_zeros((n,k,61))],-1)
    risk=t.stack([judges["mean_"+src](f).sigmoid() for src in ("ordinary","future")]).amax((0,3))
    return p.decision(panel,allow=risk<=.15)


@t.inference_mode()
def query(m,net,judges,cmd,packets,cal,target,incumbent):
    n,h=target.shape
    plans=np.empty_like(incumbent)
    action=np.empty((n,13),"f")
    for j in range(0,n,384):
        ids=np.arange(j,min(n,j+384))
        idx=np.pad(ids,(0,384-len(ids)),mode="edge")
        snapshot=p.Snapshot(m,net,cmd[idx],packets[idx],restrict(cal,idx))
        path,options,w,ref=p.candidate(snapshot,target[idx],incumbent[idx],1,"mean_dir")
        cost=p.old.summary(path,ref)
        gain=cost[:,:1,:,0]-cost[...,0]
        delta=cost[...,1:]-cost[:,:1,:,1:]
        grid,gw=snapshot.grid(path,w)
        a,b,_=filter_mean((options,gain,delta,w,grid,gw,path),h,judges)
        plans[ids],action[ids]=a[:len(ids)],b[:len(ids)]
    np.testing.assert_array_equal(incumbent[:,:1],plans[:,:1])
    return plans,action


def episode(m,net,judges,v,h,profile):
    cal={k:a for k,a in v.items()if k.startswith("fit_")}
    cmd,packet=v["cmd"].copy(),v["packet"].copy()
    state=begin(v,h)
    offsets=np.zeros((len(cmd),20),"f")
    paths,decisions,commit=[],[],[]
    for tick,stop in zip((0,4,8,12),(4,8,12,20)):
        schedule,choice=query(m,net,judges,cmd,packet,cal,v["ref"][:,tick:20],offsets[:,tick:])
        offsets[:,tick:]=schedule
        decisions.append(choice)
        commit.append(offsets.copy())
        x,y,state=advance(profile,v,h,tick,offsets[:,tick:stop],state)
        cmd=np.concatenate([cmd,x[:,:,0]],1)
        packet=np.concatenate([packet,y],1)
        paths.append(x)
    return dict(trace=np.concatenate(paths,1),plans=np.stack(commit,1),decision=np.stack(decisions,1))


def check_equivalent(x,tag,kind):
    f=token(tag,kind,1)
    assert sha(f)==read(f.with_suffix(".json"))["sha"]
    a=load(f)
    np.testing.assert_array_equal(x["decision"][...,0],a["decision"][0,:,:,0])
    np.testing.assert_array_equal(x["trace"],a["trace"][0])
    np.testing.assert_array_equal(x["plans"],a["plans"][0])


def fresh(tag,kind,m,models,judges):
    v,h=rows(tag,kind)
    which=np.repeat(assignment(tag),2)
    assert len(which)==len(v["cmd"])
    result={}
    for seed in SEEDS:
        idx=np.flatnonzero(which==seed)
        a=episode(m,models[seed],judges,restrict(v,idx),restrict(h,idx),kind)
        for k,b in a.items():
            if k not in result:
                result[k]=np.full((len(which),*b.shape[1:]),np.nan,b.dtype)
            result[k][idx]=b
    if tag=="xf_future":
        event=h["z"][1::2,16]-160
        msk=np.arange(20)[None]<=event[:,None]
        np.testing.assert_allclose(result["trace"][::2,:,0][msk],result["trace"][1::2,:,0][msk],
                                   atol=1.e-6,rtol=0.)
    return result


def gate():
    assert read(risk.ROOT/"selected.json")["picked"]["1"]=="mean_features_15"
    return risk.fetch()


def check():
    p.npred.setup()
    heads=gate()
    nets={s:p.make("belief",s) for s in SEEDS}
    x=fresh("xf_regular","base","belief",nets,heads)
    check_equivalent(x,"xf_regular","base")
    print("verified main",len(x["trace"]),flush=True)
    v=p.old.visible("pilot_shift",8)
    for m in MODELS:
        net=p.make(m,seed_for(m,6101))
        plan,a=query(m,net,heads,v["cmd"],v["packet"],{k:x for k,x in v.items()if k.startswith("fit_")},
             v["ref"][:,:20],np.zeros((8,20),"f"))
        np.testing.assert_array_equal(a[::2,0],a[1::2,0])
        np.testing.assert_allclose(plan[::2],plan[1::2],atol=1.e-6)
        print(m,flush=True)
    write(R/"pilot.json",dict(models=MODELS,paired_arms=8,equivalent=1024,version=sha(__file__)))


def run():
    lock=(R/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(R/"pilot.json")["version"]==sha(__file__)
    p.npred.setup()
    judges=gate()
    signatures={}
    for m in MODELS:
        before=sign(m)
        nets={s:p.make(m,seed_for(m,s))for s in SEEDS}
        for tag,kind in CASES:
            q=R/f"{m}_{tag}_{kind}.npz"
            b=q.with_suffix(".json")
            if not b.exists():
                start=time.monotonic()
                result=fresh(tag,kind,m,nets,judges)
                if m=="belief":
                    check_equivalent(result,tag,kind)
                save(q,**result)
                write(b,dict(sha=sha(q),version=before,seconds=time.monotonic()-start))
            assert sha(q)==read(b)["sha"] and read(b)["version"]==before
            signatures[b.name]=sha(b)
            print(m,tag,kind,len(signatures),flush=True)
        assert sign(m)==before
        del nets
    write(R/"locked.json",dict(files=signatures,version=sha(__file__)))
    score()


def score():
    sums,pairs=[],[]
    info=read(R/"locked.json")
    assert info["version"]==sha(__file__) and len(info["files"])==120
    for tag,kind in CASES:
        v,h=rows(tag,kind)
        ref=v["ref"][:,:20].astype("d")
        baseline=advance(kind,v,h,0,np.zeros_like(ref),begin(v,h))[0]
        first=recompute(baseline,h["past"],ref)
        stats={}
        for m in MODELS:
            q=R/f"{m}_{tag}_{kind}.npz"
            b=q.with_suffix(".json")
            assert info["files"][b.name]==sha(b) and read(b)["sha"]==sha(q)
            data=load(q)
            trajectory=advance(kind,v,h,0,data["plans"][:,-1],begin(v,h))[0]
            np.testing.assert_array_equal(trajectory,data["trace"])
            np.testing.assert_array_equal(trajectory[:,0],baseline[:,0])
            c=recompute(trajectory,h["past"],ref)
            d=c-first
            d[:,0]*=-1.
            np.testing.assert_allclose(c,costs(trajectory[:,None],ref,h["past"])[:,0],atol=1.e-9,rtol=0.)
            burden=(d[:,1:]>EPS).any(1)
            change=(abs(trajectory[:,:,0]-baseline[:,:,0])>EPS).any(1)
            a=d[:,0]
            hit=lambda z:z.reshape(-1,2).any(1).astype(float)
            pair=lambda z:z.reshape(-1,2).mean(1)
            r=dict(gain_mrad=pair(a),eligible_mrad=pair(np.where(burden,0.,a)),violate=hit(burden),
                 harm=hit(a< -EPS),trigger=hit(change))
            stats[m]=r
            count=int(r["trigger"].sum())
            bad=int(hit(change&burden).sum())
            tail=np.sort(r["gain_mrad"])
            sums.append(dict(group=tag,profile=kind,model=m,parents=len(tail),**{k:x.mean()for k,x in r.items()},
                     actual_triggers=count,bad_triggers=bad,rate=bad/count if count else "",
                     arms=int(change.sum()),bad_arms=int((change&burden).sum()),
                     tail_mrad=tail[:int(np.ceil(.05*len(tail)))].mean(),worst_mrad=tail.min(),
                     **dict(zip(COST_NAMES[1:],d[:,1:].mean(0)))))
        for name in MODELS[1:]:
            for key in METRICS:
                d=(stats["belief"][key]-stats[name][key])*(-1 if key in ("violate","harm") else 1)
                half=-student.ppf(.025/560,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                pairs.append(dict(group=tag,profile=kind,reference=name,parents=len(d),metric=key,
                    family=560,benefit=d.mean(),low=d.mean()-half,high=d.mean()+half,
                    positive=int(d.mean()>half),negative=int(d.mean() < -half)))
    assert len(sums)==120 and len(pairs)==560
    export(R/"swap.csv",sums)
    export(R/"swap_paired.csv",pairs)
    write(R/"done.json",dict(source=sha(__file__),locked=sha(R/"locked.json"),replays=122880,
         pairs=len(pairs),parents=2048,scores=sha(R/"swap.csv"),paired=sha(R/"swap_paired.csv")))
    print("scored",len(pairs),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        check()
    elif sys.argv[1]=="run":
        run()
    elif sys.argv[1]=="score":
        score()
    else:
        raise ValueError(sys.argv[1])
