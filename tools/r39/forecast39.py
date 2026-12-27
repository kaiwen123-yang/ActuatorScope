"""Blind P1 and P2 and frozen AK60-6 wave forecasts, plus matched historical comparators."""
from base39 import *
import torch as t
import joint39 as net
import sample39 as data
import memory_predict38 as old
import planner38 as planner
import predict38 as early
import transfer38 as ak
import bank37 as bank
import feedback37 as fb
import laws37 as laws
from latent_predict38 import setup, tensor

P=OUT/"predict"
P.mkdir(exist_ok=True)
CORE=("M_memory","M_average","M_neural","U_drive","U_worlds")
EXTRA=("equal","gru37")
LINE=(*net.METHODS,*CORE,"hot")
MODELS=(*LINE,*EXTRA)
HELD=early.HELD
WAVES=ak.wave.WAVES
FROZEN=P/"locked.json"
DISABLED={"gold","z","noise","truth","teacher","label","regime","drive","past","program","classes"}


def seeds(m):
    return (0,)if m=="hot"else (5011,5012,5013)if m=="equal"else SEEDS


PAIRS=tuple((m,s)for m in MODELS for s in seeds(m))


def trained(m):
    return m.removeprefix("M_").replace("average","memory")


def network(m,s,pilot=False):
    if m in net.METHODS:
        return net.start(m,s).eval()if pilot else net.fetch(m,s)
    if m in CORE:
        return old.load_model(trained(m),s)
    return planner.make(m,s)


def fingerprint(m,s):
    if m in net.METHODS:
        f,_,r=net.files(m,s)
        assert read(r)["model"]==sha(f)
        return sha(f)
    if m in CORE:
        return old.digest(trained(m),s)
    return planner.signature(m,s)


def source():
    return {**data.source(),**net.servo39.source(),**signed(__file__,net.__file__,old.__file__,
            planner.__file__,early.__file__,ak.__file__,fb.__file__,bank.__file__,laws.__file__)}


def initial(m,model,v):
    assert not DISABLED.intersection(v)
    y=tensor(v["packet"])
    cmd=tensor(v["cmd"])
    x=t.from_numpy(net.prev.base.features(v)).cuda()
    if m in net.METHODS:
        raw=model.posterior(x,cmd,y,False)
        p,z,h=(a[:,-1]for a in raw[:3])
        return (p,z,h),cmd[:,-1],y[:,-1]
    state,*_=old.physical(trained(m),model,v)
    return state,cmd[:,-1],y[:,-1]


def center(state):
    p,z,h=state
    return t.ones_like(p[:,:1]),(z*p[...,None]).sum(1,keepdim=True),h


def aggregate(w,path,ref):
    q,s,i=path[...,4],path[...,5],path[...,6]
    rms=lambda v:v.square().mean(-1).sqrt()
    cost=t.stack((1000.*rms(q-ref[:,None,None]),abs(i).amax(-1),rms(i),abs(s).amax(-1),rms(s)),-1)
    mass=w[:,None,:,None]
    return dict(expected=(cost*mass).sum(2),sequence=(path[...,:7]*mass[...,None]).sum(2))


def legacy(m,model,v,real):
    cal={k[4:]:x for k,x in v.items() if k.startswith("fit_")}
    if m=="hot":
        obj=planner.snapshot(m,model,v["cmd"],v["packet"],{k:x for k,x in v.items()if k.startswith("fit_")})
        mass=fb.weights("cloud",None,obj.state)
        wave,_=bank.roll(obj.xs,obj.ms,obj.delay,tensor(v["open"]))
        point=(wave*mass[:,None,None,:,None]).sum(-2)
        if real:
            return dict(sensor=point[:,0,:,:3])
        n,k=len(point),len(HELD)
        tile=lambda x:fb.tiles(x,k)
        ref=tensor(v["ref"])
        coeff=laws.config(HELD,ref.device)[None].expand(n,-1,-1).reshape(n*k,5)
        y=fb.closed("cloud",None,fb.branch_state(obj.state,k),tile(obj.xs),tile(obj.ms),tile(obj.delay),
                    tile(obj.packet),tile(ref),coeff).unflatten(0,(n,k))
        return dict(open=point,**aggregate(mass,y,ref))
    b=bank.observe(cal,v["cmd"],v["packet"])
    b["plans"]=bank.branch(b,v["open"])
    if real:
        return dict(sensor=ak.forecast(m,model,b))
    values=early.partial(m,model,dict(v,**b))
    return {k:tensor(values[k])for k in ("open","expected","sequence")}


def forward(m,model,v,real=False):
    assert not DISABLED.intersection(v)
    if m in ("hot",*EXTRA):
        return legacy(m,model,v,real)
    raw,prev,y=initial(m,model,v)
    state=center(raw)if m in net.METHODS or m=="M_average" else raw
    mass,wave=model.given(*state,prev,y,tensor(v["open"]))
    point=(wave*mass[:,None,:,None,None]).sum(2)
    if real:
        return dict(sensor=point[:,0,:,:3])
    ref=tensor(v["ref"])
    coeff=laws.config(HELD,ref.device)
    options=ref.new_zeros(len(y),len(HELD),50)
    if m=="neural":
        path=model.neural_path(raw[1],raw[0],raw[2],prev,y,ref,options,coeff)
    else:
        _,path=model.control(*state,prev,y,ref,options,coeff)
    mean=center(raw)[1][:,0]
    return dict(open=point,estimated=mean,external=mean[:,23],**aggregate(mass,path,ref))


def subset(v,ix):
    return {k:a[ix] for k,a in v.items()}


@t.inference_mode()
def predict(m,model,v,real=False):
    limit=128 if m in ("hot",*EXTRA)else 256
    kept={k:v[k]for k in v if k in ("cmd","packet","open","ref")or k.startswith("fit_")}
    assert not DISABLED.intersection(v)
    seq=[forward(m,model,subset(kept,slice(i,i+limit)),real)for i in range(0,len(v["cmd"]),limit)]
    out={k:t.cat([r[k]for r in seq]).cpu().numpy()for k in seq[0]}
    if not real:
        assert out["open"].shape[1:]==(8,10,6) and out["sequence"].shape[1:]==(3,50,7)
        np.testing.assert_allclose(out["open"][:,1,:2],out["open"][:,3,:2],rtol=2.e-5,atol=2.e-5)
    assert all(np.isfinite(a).all()for a in out.values())
    return out


def file(m,s,tag):
    return P/f"{m}_{s}_{tag}.npz"


def outputs(m,s):
    return [file(m,s,tag)for tag in (*data.TEST,*WAVES)]+[P/f"{m}_{s}.json"]


def run(m,s):
    setup()
    assert (m,s)in PAIRS
    v=read(data.ROOT/"split.json")
    stamp=fingerprint(m,s)
    model=network(m,s)
    records={}
    for tag in data.TEST:
        assert sha(data.files(tag)[2])==v["inputs"][tag]
        view=data.data(tag)
        groups=[predict(m,model,old.profile(view,i))for i in range(4)]
        packed={k:np.stack([g[k]for g in groups])for k in groups[0]}
        f=file(m,s,tag)
        save(f,**packed)
        records[tag]=[sha(f),sha(data.files(tag)[0])]
        print(m,s,tag,flush=True)
    for w in WAVES:
        f=file(m,s,w)
        save(f,**predict(m,model,ak.inputs(w),True))
        records[w]=[sha(f),sha(ak.DIR/(w+".npz"))]
    assert stamp==fingerprint(m,s)
    write(outputs(m,s)[-1],dict(weights=stamp,inputs=records,laws=[list(k)for k in HELD],source=source()))


def lock():
    inventory={}
    for m,s in PAIRS:
        f=outputs(m,s)[-1]
        b=read(f)
        assert b["source"]==source() and b["weights"]==fingerprint(m,s)
        for tag in (*data.TEST,*WAVES):
            x=data.files(tag)[0] if tag in data.TEST else ak.DIR/(tag+".npz")
            assert b["inputs"][tag]==[sha(file(m,s,tag)),sha(x)]
        inventory[f.stem]=sha(f)
    assert len(inventory)==52
    write(FROZEN,dict(sources=inventory,groups=len(inventory)*32,waves=len(inventory)*2,
          split=sha(data.ROOT/"split.json"),models=len(MODELS),training=sha(net.MODELS/"locked.json")))
    print("locked",len(inventory),flush=True)


@t.inference_mode()
def pilot():
    setup()
    z=data.data(data.PILOT)
    x=subset(old.profile(z,2),np.repeat(np.arange(6),2))
    w=subset(ak.inputs(WAVES[0]),slice(0,12))
    for m in MODELS:
        s=seeds(m)[0]
        obj=network(m,s,True)
        a=predict(m,obj,x)
        for val in a.values():
            np.testing.assert_allclose(val[::2],val[1::2],rtol=2.e-5,atol=2.e-5)
        assert predict(m,obj,w,True)["sensor"].shape==(12,10,3)
        if m in CORE and m!="M_average":
            other=old.forward(trained(m),obj,x)
            for key in ("open","sequence","expected"):
                np.testing.assert_allclose(a[key],other[key],rtol=2.e-5,atol=2.e-5)
        print(m,sorted(a),flush=True)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="pilot":
        pilot()
    elif arg=="lock":
        lock()
    else:
        run(arg,int(sys.argv[2]))
