"""Policy proposals using within-world action differences, at a fixed budget of 17 rollouts."""
import sys
import time
import numpy as np
import torch as t
from core38 import D, SRC, SEEDS, SPEC, checked, raw, physical, read, write, save, load, sha, signed
import closed38 as sim
import planner38 as p
import episode38 as exp

ROOT = D/"directions"
ROOT.mkdir(exist_ok=True)
TAGS = ("direction_track","direction_loaded","direction_restart","direction_surprise","direction_push")
KINDS = ("fixed","stencil","mean_dir","raw_dir","contrast")
MODELS = {"joint":SEEDS,"unpaired":SEEDS,"gru":SEEDS,"hot":(0,)}
for j,case in enumerate(("ordinary","heavy","restart","future","external_mix")):
    SPEC[TAGS[j]] = 3801660+j,256,160,case


def basis(h,lag,like):
    length = min(9,h-lag)
    assert length>=4
    t0 = t.linspace(0.,3.,length,device=like.device)
    y = like.new_zeros(4,h)
    y[:,lag:lag+length] = .012*(1.-(t.arange(4,device=like.device)[:,None]-t0).abs()).relu()
    return y


def correct(before,perturb,lag):
    alt = before[:,None]+perturb
    x = t.cat((alt[:,:,:lag],alt[:,:,lag:].clamp(-.0294,.0294)),2)
    return x


def first(before,b,lag):
    repeats = t.stack((b,-b),1).flatten(0,1)[None]
    a = correct(before,repeats,lag)
    zero = before.clone()
    zero[:,lag:] = 0.
    return t.cat([before[:,None],zero[:,None],a],1)


def solve_direction(D,w,policy):
    # D (episode, hypothesis, cost, direction) is in dimensionless reference units.
    average = (D*w[:,:,None,None]).sum(1)
    centered = D-average[:,None]
    cov = (centered.transpose(-1,-2)@centered*w[:,:,None,None]).sum(1)
    g = average[:,0]
    if policy=="mean_dir":
        initial = g
    else:
        eye = t.eye(4,device=g.device,dtype=g.dtype)
        initial = t.linalg.solve(eye+2.*cov,g[...,None]).squeeze(-1)
    norm = lambda x:x/x.abs().amax(-1,keepdim=True).clamp_min(1.e-6)
    load = average[:,1:]
    normals = load/load.norm(dim=-1,keepdim=True).clamp_min(1.e-6)
    a = initial
    if policy!="raw_dir":
        for _ in range(3):
            for b in normals.unbind(1):
                a = a-(a*b).sum(-1,keepdim=True).relu()*b
    projected = norm(a)
    unfiltered = norm(initial)
    brake = norm(-normals.sum(1))
    return t.stack((.35*projected,.7*projected,1.2*projected,2.*projected,
                    .55*unfiltered,1.5*unfiltered,brake),1),cov


def second(policy,estimate,w,ref,before,b,lag):
    if policy=="stencil":
        d = before.new_tensor([[1.,1.,-1.,-1.],[-1.,-1.,1.,1.],[1.,1.,1.,1.],
                          [-1.,-1.,-1.,-1.],[.5,-.5,-1.,.5],[-.5,.5,1.,-.5],[-.9,.3,.5,-.2]])
        return correct(before,(d@b)[None],lag)
    prices = p.summary(estimate,ref)
    d = (prices[:,2::2]-prices[:,3::2])*.5
    directions = (d*ref.new_tensor([-1.,10.,10.,10.,10.])).permute(0,2,3,1)
    coef,_ = solve_direction(directions,w,policy)
    return correct(before,coef@b,lag)


@t.inference_mode()
def solver(name,net,u,rx,fit,target,incumbent,lag,rule,check=False):
    n,h = target.shape
    obs = p.snapshot(name,net,u,rx,fit)
    ref = p.bank.tensor(target)
    old = p.bank.tensor(incumbent)
    b = basis(h,lag,old)
    if rule=="fixed":
        common = p.bank.tensor(sim.static_menu(target,incumbent,lag))
        a = common[:,:10]
    else:
        a = first(old,b,lag)
    prefix,w = obs.preview(ref,a)
    more = common[:,10:] if rule=="fixed" else second(rule,prefix,w,ref,old,b,lag)
    suffix,weights = obs.preview(ref,more)
    plans = t.cat((a,more),1)
    path = t.cat((prefix,suffix),1)
    if check:
        t.testing.assert_close(w,weights,rtol=0.,atol=1.e-7)
        assert plans.shape==(n,17,h) and a.shape[1]==10 and more.shape[1]==7
        assert plans.abs().max()<.029401
        assert (plans[:,:,:lag]==old[:,None,:lag]).all()
        if name=="gru" and rule=="contrast":
            comp = second("mean_dir",prefix,w,ref,old,b,lag)
            t.testing.assert_close(comp,more,atol=1.e-7,rtol=1.e-5)
    y = p.summary(path,ref)
    gain = y[:,:1,:,0]-y[...,0]
    cost = y[...,1:]-y[:,:1,:,1:]
    grid,gw = p.dense(obs,path,w)
    sel,rank,g,pressure = p.select(gain,cost,w,grid,gw,"mean")
    rows = t.arange(n,device=old.device)
    delta = t.cat((g[...,None],pressure),-1)
    info = t.cat([sel[:,None],t.isfinite(rank).sum(1,keepdim=True)-1,g[rows,sel,None],
                  pressure[rows,sel],delta[rows,sel],w.max(1).values[:,None]],1)
    assert t.isfinite(info).all() and (pressure[rows,sel]<=sim.EPS+1.e-8).all()
    return plans[rows,sel].cpu().numpy(),info.cpu().numpy(),delta.cpu().numpy()


def sign():
    return signed(__file__,exp.__file__,p.__file__,sim.__file__,sim.sim.__file__)


def pilot():
    t.manual_seed(3801660)
    a = t.randn(64,8,5,4,dtype=t.double)
    w = t.randn(64,8,dtype=t.double).softmax(-1)
    direction,m = solve_direction(a,w,"contrast")
    pair = a[:,:,None]-a[:,None]
    manual = .5*((pair.transpose(-2,-1)@pair)*(w[:,:,None]*w[:,None])[:,:,:,None,None]).sum((1,2))
    t.testing.assert_close(m,manual,atol=1.e-10,rtol=1.e-10)
    assert t.linalg.eigvalsh(m).min()>-1e-10
    c,_ = solve_direction(a[:,:1],w.new_ones(64,1),"contrast")
    d,_ = solve_direction(a[:,:1],w.new_ones(64,1),"mean_dir")
    t.testing.assert_close(c,d)
    tag = "pilot_shift"
    v = p.visible(tag,8)
    h = {k:x[:8] for k,x in checked(tag,"teacher",("z","x","noise","past")).items()}
    info = {}
    for name in ("joint","gru","hot"):
        net = p.make(name,MODELS[name][0])
        original = exp.episode(tag,name,net,4,"mean",v,h)
        for rule in KINDS:
            result = exp.episode(tag,name,net,4,rule,v,h,solver,True)
            report = exp.replay(tag,result,v,h,4)
            if rule=="fixed":
                gap = abs(result["trace"]-original["trace"]).max()
                info[name] = float(gap)
                assert gap<1.e-5,gap
            if name=="gru" and rule=="mean_dir":
                single = result["plans"].copy()
            if name=="gru" and rule=="contrast":
                np.testing.assert_allclose(single,result["plans"],atol=1.e-7)
            print(name,rule,"ok",flush=True)
    write(ROOT/"pilot.json",dict(max_covariance_error=float((m-manual).abs().max()),
                                 minimum_eigenvalue=float(t.linalg.eigvalsh(m).min()),
                                 fixed_maximum=info,version=sign()))


def prepare():
    import prepare38 as adapter
    adapter.fit37.motor.setup()
    for tag in TAGS:
        sim.sim.create(tag)
        adapter.prepare(tag)
    found = set()
    import hashlib
    for tag in SPEC:
        v = checked(tag,fields=("cmd","packet"))
        for u,r in zip(v["cmd"][::2,:48],v["packet"][::2,:48]):
            key = hashlib.sha256(u.tobytes()+r.tobytes()).digest()
            assert key not in found
            found.add(key)
    for f in sorted((D/"information").glob("*_38016*.npz")):
        v = load(f,"commands","packet")
        for u,r in zip(v["commands"][:,:48],v["packet"][:,:48]):
            key = hashlib.sha256(u.tobytes()+r.tobytes()).digest()
            assert key not in found
            found.add(key)
    write(ROOT/"data.json",dict(total_checked=len(found),new={tag:{**read(raw(tag,"index")),
              "physics":sha(physical(tag))}for tag in TAGS}))


def version(name,seed):
    return dict(code=sign(),data=sha(ROOT/"data.json"),model=p.signature(name,seed))


def trial(name,seed,rule):
    assert seed in MODELS[name] and rule in KINDS
    assert sign()==read(ROOT/"pilot.json")["version"]
    token = f"{name}_{seed}_{rule}"
    spec = version(name,seed)
    net = p.make(name,seed)
    for tag in TAGS:
        f = ROOT/f"{token}_{tag}.npz"
        if f.with_suffix(".json").is_file():
            rec = read(f.with_suffix(".json"))
            assert rec["version"]==spec and rec["sha"]==sha(f)
            continue
        start = time.monotonic()
        v = p.visible(tag)
        h = checked(tag,"teacher",("x","z","noise","past"))
        result = exp.episode(tag,name,net,4,rule,v,h,solver)
        save(f.with_suffix(".trajectory.npz"),**result)
        response = sha(f.with_suffix(".trajectory.npz"))
        ledger = exp.replay(tag,result,v,h,4)
        save(f,**ledger)
        write(f.with_suffix(".json"),dict(sha=sha(f),trajectory=response,
              version=spec,seconds=time.monotonic()-start))
        print(token,tag,flush=True)


if __name__=="__main__":
    p.frozen.setup()
    key = sys.argv[1]
    if key=="check":
        pilot()
    elif key=="prepare":
        prepare()
    else:
        trial(key,int(sys.argv[2]),sys.argv[3])
