"""Only forecast inputs enter the observer. Physics labels live in program_data38 and program_score38."""
import sys
from pathlib import Path
import numpy as np
import torch as t
from core38 import SRC,SEEDS,sha,read,write,save,signed,load
from program_data38 import U,S,KINDS,TEST,PILOT,data,filenames
import program_observer38 as model
import latent_observer38 as prior
import horizon_train38 as tfit
import horizon_predict38 as teval
from latent_predict38 import tensor,setup
from predict38 import HELD
import transfer38 as real
import bank37,laws37

OLD=("T_neural","T_point")
CHANGE=("original","all")
METHODS=(*model.METHODS,*OLD,*CHANGE)
JOBS=tuple((m,s)for m in METHODS for s in SEEDS)
PRE=U/"pred"
LOCK=PRE/"locked.json"
AUX=U/"records"


def source():
    return signed(__file__,model.__file__,model.physics.__file__,SRC/"latent38.cu",SRC/"program_data38.py",
                  prior.__file__,tfit.__file__,teval.__file__,laws37.__file__,bank37.__file__)


def base(m):
    return "drive" if m in CHANGE else m.removeprefix("T_")


def fetch(m,s):
    return tfit.fetch(base(m),"long",s) if m in OLD else model.fetch(base(m),s)


def checkpoint(m,s):
    f=tfit.stem(base(m),"long",s) if m in OLD else U/"models"/f"{base(m)}_{s}.pt"
    meta=read(f.with_suffix(".json"))
    digest=sha(f)
    assert digest==meta["sha" if m in OLD else "weights"]
    return digest


def profile(x,i):
    return {k:v[i]for k,v in x.items()}


def carrier(v):
    c={k[4:]:x for k,x in v.items()if k.startswith("fit_")}
    r=bank37.observe(c,v["cmd"],v["packet"])
    return {k:r[k]for k in ("context","coast","rx","evidence")}


def prep(tag):
    assert tag in TEST
    setup()
    v=data(tag)
    values=[carrier(profile(v,i))for i in range(4)]
    f=PRE/(tag+".prior.npz")
    save(f,**{k:np.stack([a[k] for a in values])for k in values[0]})
    write(f.with_suffix(".json"),dict(input=sha(filenames(tag)[0]),sha=sha(f),program=source()))
    print(tag,len(values))


def histories(m,net,v,mode="main"):
    y=tensor(v["packet"])
    if m in OLD:
        feat=prior.signals(v["cmd"],v["packet"],{k:v[k]for k in ("context","coast","rx","evidence")})
        state=net.state(t.from_numpy(feat).cuda(),y[:,48:])
        return state,None
    signals=t.from_numpy(model.features(v)).cuda()
    state,quality,program=net.choice(signals,y,m if m in CHANGE else mode)
    return state,dict(mass=quality,estimated=program)


def advance(m,net,state,prev,y,ref,correction,coeff):
    if m=="T_neural":
        path=teval.diag.neural(net,state,prev,y,ref,correction,coeff,True)
        return y.new_ones((len(y),1)),path[:,:,None]
    return net.control(*state,prev,y,ref,correction,coeff)


@t.inference_mode()
def partial(m,net,v,device=False):
    state,fields=histories(m,net,v)
    prev,y=tensor(v["cmd"][:,-1]),tensor(v["packet"][:,-1])
    u=tensor(v["open"])
    w,tr=net.given(*state,prev,y,u)
    out=(tr*w[:,None,:,None,None]).sum(2)
    if device:
        return dict(sensor=out[:,0,:,:3].cpu().numpy())
    target=tensor(v["ref"])
    coeff=laws37.config(HELD,target.device)
    correction=target.new_zeros((len(target),len(HELD),50))
    weight,path=advance(m,net,state,prev,y,target,correction,coeff)
    t.testing.assert_close(w,weight,atol=1.e-6,rtol=0.)
    t.testing.assert_close(weight.sum(1),t.ones_like(weight[:,0]),atol=2.e-6,rtol=0.)
    t.testing.assert_close(path[:,:,:,0,0],path[:,:,:1,0,0].expand(-1,-1,path.shape[2]),atol=1.e-6,rtol=0.)
    q,s,i=path[...,4],path[...,5],path[...,6]
    rms=lambda x:x.square().mean(-1).clamp_min(1.e-18).sqrt()
    cost=t.stack([1000.*rms(q-target[:,None,None]),i.abs().amax(-1),rms(i),s.abs().amax(-1),rms(s)],-1)
    val=dict(open=out,sequence=(path[...,:7]*w[:,None,:,None,None]).sum(2),
        expected=(cost*w[:,None,:,None]).sum(2),external=(state[0]*state[1][...,23]).sum(1))
    if fields is not None:
        val.update(fields)
    return {k:v.cpu().numpy()for k,v in val.items()}


def path(m,s,tag):
    return PRE/f"{m}_{s}_{tag}.npz"


def akfile(m,s,wave):
    return AUX/f"{m}_{s}_{wave}.npz"


def calculate(m,net,v,device=False):
    n=len(v["cmd"])
    y=[partial(m,net,{k:a[j:j+256]for k,a in v.items()},device)for j in range(0,n,256)]
    return {k:np.concatenate([b[k]for b in y])for k in y[0]}


@t.inference_mode()
def run(m,s):
    setup()
    assert (m,s)in JOBS
    net=fetch(m,s)
    initial=checkpoint(m,s)
    records={}
    for tag in TEST:
        v=data(tag)
        if m in OLD:
            p=PRE/(tag+".prior.npz")
            r=read(p.with_suffix(".json"))
            assert r["sha"]==sha(p) and r["input"]==sha(filenames(tag)[0]) and source()==r["program"]
            v.update(load(p))
        y=[calculate(m,net,profile(v,j))for j in range(len(KINDS))]
        outputs={k:np.stack([z[k]for z in y])for k in y[0]}
        assert outputs["open"].shape==(4,1024,8,10,6)
        assert outputs["sequence"].shape==(4,1024,3,50,7)
        np.testing.assert_allclose(outputs["open"][:,:,1,:2],outputs["open"][:,:,3,:2],
                                   rtol=2.e-5,atol=2.e-5)
        f=path(m,s,tag)
        save(f,**outputs)
        records[tag]=[sha(f),sha(filenames(tag)[0])]
        print(m,s,tag,flush=True)
    for wave in real.wave.WAVES:
        f=akfile(m,s,wave)
        save(f,**calculate(m,net,real.inputs(wave),True))
        records[wave]=[sha(f),sha(real.DIR/(wave+".npz"))]
    assert initial==checkpoint(m,s)
    write(PRE/f"{m}_{s}.json",dict(method=m,seed=s,weights=initial,laws=[list(q)for q in HELD],
             source=source(),records=records))


def lock():
    inventory={}
    for m,s in JOBS:
        f=PRE/f"{m}_{s}.json"
        meta=read(f)
        assert meta["weights"]==checkpoint(m,s) and meta["source"]==source()
        assert meta["laws"]==[list(q)for q in HELD]
        for tag in TEST:
            assert meta["records"][tag]==[sha(path(m,s,tag)),sha(filenames(tag)[0])]
        for wave in real.wave.WAVES:
            assert meta["records"][wave]==[sha(akfile(m,s,wave)),sha(real.DIR/(wave+".npz"))]
        inventory[f.stem]=sha(f)
    write(LOCK,dict(count=len(inventory),conditions=len(inventory)*32,files=inventory,real=len(inventory)*2))
    print(len(inventory),len(inventory)*32)


@t.inference_mode()
def pilot():
    setup()
    v=data(PILOT)
    ids=np.repeat(np.arange(8),2)
    x={k:a[ids] for k,a in v.items()}
    x.update(carrier(x))
    rows=[]
    for m in METHODS:
        t.manual_seed(6101)
        net=fetch(m,6101) if m in OLD else model.Joint(base(m)).eval().cuda()
        r=partial(m,net,x)
        bumped={k:a.copy()for k,a in x.items()}
        bumped["open"][:,:,6:]*=-.5
        bumped["ref"][:,13:]*=-.5
        b=partial(m,net,bumped)
        np.testing.assert_array_equal(r["open"][:,:,:6],b["open"][:,:,:6])
        np.testing.assert_array_equal(r["sequence"][:,:,:13],b["sequence"][:,:,:13])
        for q in r.values():
            np.testing.assert_allclose(q[::2],q[1::2],rtol=2.e-5,atol=2.e-5)
            assert np.isfinite(q).all()
        if m in OLD:
            old=teval.extract(base(m),net,x)
            for key in ("open","sequence","expected","external"):
                np.testing.assert_allclose(r[key],old[key],atol=3.e-5,rtol=1.e-5)
        measured={k:z[:16]for k,z in real.inputs("chirp").items()}
        assert partial(m,net,measured,True)["sensor"].shape==(16,10,3)
        rows.append(dict(method=m,batch=len(ids),compared_old=m in OLD))
        print(m,"ok",flush=True)
    write(S/"prediction_pilot.json",dict(models=rows,source=source()))


if __name__=="__main__":
    op=sys.argv[1]
    if op=="pilot":
        pilot()
    elif op=="lock":
        lock()
    elif op=="prep":
        prep(sys.argv[2])
    else:
        run(op,int(sys.argv[2]))
