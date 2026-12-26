"""Freeze all signed M trajectories before soliciting the reference plant or the recorded labels."""
import sys
import torch as t
import numpy as np
from core38 import D,DOC,SRC,SEEDS,SPEC,read,load,save,write,sha,signed
import memory_data38 as sample
from memory_data38 import M,S,KINDS,TEST
import memory_observer38 as net
import memory_train38 as fit
import program_predict38 as up
from program_predict38 import tensor,setup,HELD,profile,real
import laws37

OLD=("U_drive","U_worlds")
MODELS=(*net.METHODS,*OLD)
TASKS=tuple((m,s)for m in MODELS for s in SEEDS)
A=M/"pred"
LOCK=A/"locked.json"


def load_model(m,s):
    return up.fetch(m[2:],s)if m in OLD else net.fetch(m,s)


def digest(m,s):
    if m in OLD:
        return up.checkpoint(m[2:],s)
    f=fit.model_file(m,s)
    info=read(f.with_suffix(".json"))
    assert info["recipe"]==fit.recipe(m,s) and info["model"]==sha(f)
    assert info["steps"]==3072 and info["resume"]==sha(f.with_suffix(".resume"))
    return info["model"]


def origin():
    return {**fit.source(),**up.source(),**sample.source(),**signed(__file__,real.__file__)}


def physical(m,observer,v):
    assert not any(k in v for k in ("x","z","past","noise","truth","classes","program"))
    act=tensor(v["cmd"])
    received=tensor(v["packet"])
    feats=t.from_numpy(net.base.features(v)).cuda()
    state,p,drive=observer.choice(feats if m in OLD else (feats,act),received)
    return state,p,drive,act[:,-1],received[:,-1]


def forward(m,model,v,is_record=False):
    state,p,drive,prev,y=physical(m,model,v)
    mass,path=model.given(*state,prev,y,tensor(v["open"]))
    default=(path*mass[:,None,:,None,None]).sum(2)
    if is_record:
        return dict(sensor=default[:,0,:,:3].cpu().numpy())
    target=tensor(v["ref"])
    coef=laws37.config(HELD,target.device)
    w,trial=model.control(*state,prev,y,target,target.new_zeros(len(y),len(HELD),50),coef)
    t.testing.assert_close(w,mass,atol=1.e-6,rtol=0.)
    t.testing.assert_close(w.sum(1),t.ones_like(w[:,0]),atol=2.e-6,rtol=0.)
    t.testing.assert_close(trial[:,:,:,0,0],trial[:,:,:1,0,0].expand_as(trial[:,:,:,0,0]),rtol=0.,atol=1.e-6)
    q,s,i=trial[...,4],trial[...,5],trial[...,6]
    rms=lambda b:b.square().mean(-1).clamp_min(1.e-18).sqrt()
    cost=t.stack([1000.*rms(q-target[:,None,None]),abs(i).amax(-1),rms(i),abs(s).amax(-1),rms(s)],-1)
    values=dict(open=default,sequence=(trial[...,:7]*w[:,None,:,None,None]).sum(2),
            expected=(w[:,None,:,None]*cost).sum(2),external=(state[0]*state[1][...,23]).sum(-1),
            mass=p,estimated=drive)
    return {k:a.cpu().numpy()for k,a in values.items()}


def evaluate(m,model,v,is_record=False):
    n=len(v["cmd"])
    batches=[forward(m,model,{k:x[j:j+256]for k,x in v.items()},is_record)for j in range(0,n,256)]
    return {k:np.concatenate([a[k]for a in batches])for k in batches[0]}


def output(m,s,tag):
    return A/f"{m}_{s}_{tag}.npz"


def receipt(m,s):
    return A/f"{m}_{s}.json"


@t.inference_mode()
def run(m,s):
    assert (m,s)in TASKS
    setup()
    register=read(S/"distinct.json")
    assert register["new"]==6144 and register["signature"]==sample.source()
    weight=digest(m,s)
    model=load_model(m,s)
    records={}
    for tag in TEST:
        view=sample.data(tag)
        parts=[evaluate(m,model,profile(view,i)) for i in range(4)]
        y={k:np.stack([a[k] for a in parts]) for k in parts[0]}
        assert y["open"].shape==(4,1024,8,10,6) and y["sequence"].shape==(4,1024,3,50,7)
        np.testing.assert_allclose(y["open"][:,:,1,:2],y["open"][:,:,3,:2],atol=2.e-5,rtol=2.e-5)
        f=output(m,s,tag)
        save(f,**y)
        records[tag]=[sha(f),sha(sample.paths(tag)[0])]
        print(m,s,tag,flush=True)
    for wave in real.wave.WAVES:
        f=output(m,s,wave)
        save(f,**evaluate(m,model,real.inputs(wave),True))
        records[wave]=[sha(f),sha(real.DIR/(wave+".npz"))]
    assert weight==digest(m,s)
    write(receipt(m,s),dict(method=m,seed=s,files=records,weights=weight,source=origin(),
                            laws=[list(q)for q in HELD],split=sha(S/"distinct.json")))


def lock():
    inventory={}
    for m,s in TASKS:
        r=receipt(m,s)
        a=read(r)
        assert a["weights"]==digest(m,s) and a["source"]==origin() and a["split"]==sha(S/"distinct.json")
        assert a["laws"]==[list(q)for q in HELD] and a["method"]==m and a["seed"]==s
        for tag in TEST:
            assert a["files"][tag]==[sha(output(m,s,tag)),sha(sample.paths(tag)[0])]
        for wave in real.wave.WAVES:
            assert a["files"][wave]==[sha(output(m,s,wave)),sha(real.DIR/(wave+".npz"))]
        inventory[r.stem]=sha(r)
    write(LOCK,dict(models=len(TASKS),conditions=32*len(TASKS),waves=2*len(TASKS),files=inventory))
    print("locked",len(TASKS),32*len(TASKS),flush=True)


@t.inference_mode()
def test():
    setup()
    v=sample.u.data(sample.u.PILOT)
    ids=np.repeat(np.arange(8),2)
    x={k:a[ids] for k,a in v.items()}
    check=[]
    for m in MODELS:
        t.manual_seed(6101)
        model=net.base.Joint(m[2:]).cuda().eval()if m in OLD else net.Observer(m).cuda().eval()
        a=forward(m,model,x)
        for b in a.values():
            assert np.isfinite(b).all()
            np.testing.assert_allclose(b[::2],b[1::2],atol=2.e-5,rtol=2.e-5)
        if m in OLD:
            compare=up.partial(m[2:],model,x)
            for k in a:
                np.testing.assert_array_equal(a[k],compare[k])
        rec=forward(m,model,{k:b[:16]for k,b in real.inputs("chirp").items()},True)
        assert rec["sensor"].shape==(16,10,3)
        print(m,"verified",flush=True)
        check.append(dict(method=m,rows=16,reference=m in OLD))
    write(S/"prediction_pilot.json",dict(methods=check,source=origin()))


if __name__=="__main__":
    op=sys.argv[1]
    if op=="lock":
        lock()
    elif op=="test":
        test()
    else:
        run(op,int(sys.argv[2]))
