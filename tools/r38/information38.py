"""Privileged two-state value of digital evidence. No learned estimator sees these likelihoods."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import t

from core38 import D, SRC, read, write, save, signed, sha, load
from base37 import SIGMA, UNIT
import plant38 as sim
from plant38 import draw

ROOT = D/"information"
ROOT.mkdir(exist_ok=True)
KINDS = ("stationary","load","dry","gear","clock","mix","external")
PREFIXES = ("hold","natural","probe")
CUTS = (0,1,2,4,6,8)
MC = 512


def make(seed,kind,n=256):
    rng = np.random.default_rng([seed,3812])
    z,u = draw.devices(seed,n,160,rng.random(n)<.35,np.zeros(n,bool))
    u[:,-24:] = 0.
    u = draw.duplicate(u)
    z = np.column_stack([draw.duplicate(z),np.zeros(2*n)])
    at = np.full(n,160)
    draw.intervene(z,np.array([kind]*n),at,rng)
    if kind=="external":
        z[1::2,16] = 160
        z[1::2,23] = rng.choice([-1.,1.],n)*rng.uniform(.04,.15,n)
    x,past,_ = sim.simulate(z,u)
    np.testing.assert_array_equal(past[::2],past[1::2])
    sign = rng.choice([-1.,1.],(n,1))
    first = -sign*rng.uniform(.012,.033,(n,1))*np.sin(np.arange(1,9)*np.pi/8)
    first[:,-1] = 0.
    goal = sign*rng.uniform(.018,.043,(n,1))
    def target(j):
        return goal*np.minimum(1.,(j+1)/4.)*np.clip((11.-j)/3.,0.,1.)
    tick = np.arange(10)[None]
    suffix = target(tick)
    ahead = target(tick+rng.uniform(1.25,3.25,(n,1)))
    plans = np.stack([suffix,ahead],1)
    pulse = sign*np.array([.012,-.012,-.012,.012,0.,0.,0.,0.])
    schedules = np.stack([first*0.,first,first+pulse],1)
    assert (abs(np.diff(np.concatenate([schedules,np.zeros((n,3,1))],2),axis=2))<=.047).all()
    assert (abs(np.diff(plans,axis=2,prepend=0.))<=.047).all()
    assert max(abs(plans).max(),abs(schedules).max())<.15
    data = dict(commands=u[::2],z=z,initial=x,packet=sim.ref.receive(past[::2],rng.normal(size=(n,160,3))*SIGMA),
                schedule=schedules,plans=plans,ref=np.concatenate([first,suffix],1),
                noise=rng.normal(size=(n,8,3))*SIGMA)
    return data


def execute(data,j):
    z,x = data["z"],data["initial"]
    cmd = draw.duplicate(data["schedule"][:,j])
    a = draw.duplicate(data["plans"])
    terminal,y,p = sim.simulate(z,cmd,x,np.zeros(len(x)),160,4,True)
    suffix,cost = sim.fork(z,np.zeros((len(x),168)),terminal,a,dense=True)
    assert (cmd[:,-1]==0.).all()
    sig = y[...,:3].reshape(-1,2,8,3)
    path = np.concatenate([np.repeat(y[:,None,:,3],2,1),suffix[...,3]],2)
    error = path-draw.duplicate(data["ref"])[:,None,:]
    costs = {key:1000*np.sqrt((error[:,:,start:]**2).mean(-1)).reshape(-1,2,2)
             for key,start in [("all",0),("suffix",8)]}
    # Evaluate burdens inside a world, and on the complete probe plus task.
    effort = np.concatenate([np.repeat(p[:,None],2,1),cost],2)
    burden = np.stack([effort[...,0].max(2),np.sqrt(effort[...,1].mean(2)),
                       effort[...,2].max(2),np.sqrt(effort[...,3].mean(2))],-1)
    return sig,costs,burden.reshape(-1,2,2,4)


def logp(value,mean):
    # Reflect to the lower tail before differencing to avoid 1-1 cancellation.
    a = abs(value-mean)
    return np.log((ndtr((.5*UNIT-a)/SIGMA)-ndtr((-.5*UNIT-a)/SIGMA)).clip(1.e-300))


def ratio(sample,means):
    log = logp(sample,means[1])-logp(sample,means[0])
    return np.pad(np.cumsum(log.sum(-1),1),((0,0),(1,0)))[:,CUTS]


def gaussian(advantage,d):
    g,h = advantage
    if g*h>=0:
        return np.zeros_like(d)
    a,b = abs(g)/2.,abs(h)/2.
    L = np.log(a/b)
    safe = np.where(d==0,1.,d)
    loss = a*ndtr(-safe/2.-L/safe)+b*ndtr(-safe/2.+L/safe)
    return np.where(d==0,0.,min(a,b)-loss)


def sample_choice(g,lr):
    if g[0]*g[1]>=0:
        return np.full_like(lr,g.mean()>0,dtype=bool)
    threshold = np.log(abs(g[0])/abs(g[1]))
    return lr>threshold if g[1]>0 else lr<threshold


def ideal(cost,lr,d,burden):
    gain = cost[:,0]-cost[:,1]
    before = cost.mean(0).min()
    perfect = before-cost.min(1).mean()
    picked = sample_choice(gain,lr)
    base = cost[:,None,None,0]
    risk = ((burden[:,1]-burden[:,0])>1.e-7).any(-1)
    trials = (base-picked*gain[:,None,None]).mean(0)
    digital = before-trials.mean(0)
    split = trials[:MC//2].mean(0)-trials[MC//2:].mean(0)
    analog = gaussian(gain,d)
    assert abs(digital[0])<1.e-10
    assert (np.diff(analog)>-1.e-10).all() and (analog<=perfect+1.e-10).all()
    return dict(analog=analog,digital=digital,loss=trials.mean(0),chance=perfect+np.zeros(len(CUTS)),
                no_read=before+np.zeros(len(CUTS)),split=split,action=picked.mean((0,1)),
                conflict=(gain.prod()<0)+np.zeros(len(CUTS)),
                violation=(picked*risk[:,None,None]).mean((0,1)))


def compute(seed,kind,n=256):
    inputs = make(seed,kind,n)
    stamp = ROOT/(kind+"_"+str(seed))
    save(stamp.with_suffix(".npz"),**inputs)
    summary = {}
    for a,policy in enumerate(PREFIXES):
        obs,cost,burden = execute(inputs,a)
        values = defaultdict(list)
        for j in range(n):
            means = obs[j]
            gap = np.sum(((means[1]-means[0])/SIGMA)**2,1)
            d = np.sqrt(np.r_[0.,np.cumsum(gap)])[list(CUTS)]
            needed = any(np.prod(c[j,:,0]-c[j,:,1])<0 for c in cost.values())
            if needed:
                noise = np.random.default_rng([seed,4851,j]).standard_normal((MC,8,3))*SIGMA
                lr = np.stack([ratio(sim.ref.receive(x[None],noise),means)for x in means])
            else:
                lr = np.zeros((2,MC,len(CUTS)))
            values["distance"].append(d)
            for label,c in cost.items():
                row = ideal(c[j],lr,d,burden[j])
                for k,v in row.items():
                    values[label+"_"+k].append(v)
                for q,key in enumerate(["peak_A","rms_A","peak_Nm","rms_Nm"]):
                    choice = sample_choice(c[j,:,0]-c[j,:,1],lr)
                    effort = burden[j,:,:,q]
                    avg = (effort[:,0,None]+choice.mean(1)*(effort[:,1]-effort[:,0])[:,None]).mean(0)
                    values[label+"_"+key].append(avg)
        summary.update({policy+"_"+k:np.stack(v)for k,v in values.items()})
        if kind=="stationary":
            assert abs(summary[policy+"_all_digital"]).max()<1.e-10
        print(kind,policy,"conflict",int(summary[policy+"_all_conflict"][:,0].sum()),
              "value",summary[policy+"_all_digital"][:,-1].mean(),flush=True)
    out = ROOT/f"result_{kind}.npz"
    save(out,**summary)
    write(out.with_suffix(".json"),dict(seed=seed,kind=kind,parents=n,inputs=sha(stamp.with_suffix(".npz")),
                                      output=sha(out),code=signed(__file__,sim.__file__)))


def table(key,rows):
    with (ROOT/key).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report():
    totals = []
    tests = []
    inputs = []
    for i,kind in enumerate(KINDS):
        f = ROOT/f"result_{kind}.npz"
        m = read(f.with_suffix(".json"))
        assert m["output"]==sha(f) and m["seed"]==3801601+i and m["parents"]==256
        inputs.append(m)
        z = load(f)
        for policy in PREFIXES:
            for stage in ("all","suffix"):
                pre = policy+"_"+stage+"_"
                arr = {k[len(pre):]:x for k,x in z.items()if k.startswith(pre)}
                for j,k in enumerate(CUTS):
                    row = dict(group=kind,stage=stage,prefix=policy,received=k,compute_ms=(8-k)*20,
                               parents=m["parents"],white_distance=z[policy+"_distance"][:,j].mean())
                    row.update({key:x[:,j].mean()for key,x in arr.items()})
                    row["conditional_violation"] = row["violation"]/row["action"] if row["action"] else ""
                    totals.append(row)
        diff = lambda k:z["probe_all_"+k][:,-1]-z["natural_all_"+k][:,-1]
        info = diff("digital")
        net = -diff("loss")
        mech = -diff("no_read")
        np.testing.assert_allclose(net,info+mech,atol=1.e-10)
        for label,d in [("extra_information",info),("total_gain",net)]:
            width = t.ppf(1.-.025/14,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            tests.append(dict(group=kind,measure=label,parents=len(d),gain_mrad=d.mean(),low=d.mean()-width,
                              high=d.mean()+width,mechanical_mrad=mech.mean(),information_mrad=info.mean(),
                              split_difference=diff("split").mean(),harm=int((d< -1.e-9).sum())))
    table("information.csv",totals)
    table("information_paired.csv",tests)
    write(ROOT/"information_inputs.json",inputs)


def pilot():
    # Equal stakes analytic limit and quantized support check with a nonzero shift.
    d = np.array([0.,.1,1.,5.,30.])
    np.testing.assert_allclose(gaussian(np.array([-2.,2.]),d),2*ndtr(d/2)-1.,atol=1.e-14)
    assert not gaussian(np.array([1.,2.]),d).any()
    for unit,s in zip(UNIT,SIGMA):
        z = np.arange(-100,101)*unit
        p = ndtr((z+.5*unit)/s)-ndtr((z-.5*unit)/s)
        assert abs(p.sum()-1.)<1.e-12
    compute(3801600,"mix",32)


if __name__=="__main__":
    if sys.argv[1]=="check":
        pilot()
    elif sys.argv[1]=="report":
        report()
    else:
        kind = sys.argv[1]
        compute(3801601+KINDS.index(kind),kind)
