"""Privileged two-arm likelihood and real plant continuation. Does not expose labels to deployment."""
from base39 import *
import probe_data39 as data
from probe_data39 import ROOT, KIND, TAGS, u, UNIT
from program_predict38 import profile
import closed38 as sim
import teacher39
import control_audit38 as audit
import probe_screen39 as action
import torch as t

T=ROOT/"physical"
T.mkdir(exist_ok=True)


def shape(a,n):
    return a.reshape(n,2,5,*a.shape[1:])


def expand(x):
    return np.repeat(x,5,axis=0)


def prefix(v,h,k,case):
    n=len(v["cmd"])
    a=v["plans"]
    cmd=np.repeat(a,2,0).reshape(n*10,4)
    dev=expand(h["z"])
    start=expand(h["x"])
    prev=np.repeat(v["cmd"][:,-1],10,axis=0)
    end,raw,grid,_=u.simulate(k,dev,cmd,start,prev,160,4,True)
    packet=u.basic.ref.receive(raw,expand(h["noise"][:,:4]))
    first=shape(np.concatenate([cmd[...,None],raw[...,:6],grid],2),n)
    actual=shape(packet,n)
    pred=shape(raw[...,:3],n)
    post=data.conditional(actual,pred)
    assert np.array_equal(first[:,:,:,:1],np.broadcast_to(first[:,:,:1,:1],first[:,:,:,:1].shape))
    if case in ("stationary","late"):
        assert np.array_equal(first[:,0],first[:,1]) and (post==.5).all()
    assert np.isfinite(first).all()and np.isfinite(actual).all()
    return (end,cmd[:,-1],packet[:,-1]),actual,first,post


def file(tag,k,what):
    return T/f"{tag}_{k}_{what}.npz"


def observe(tag,k):
    action.fetch(tag,k)
    v,h=(profile(data.view(tag,y),KIND.index(k))for y in (False,True))
    _,a,_,_=prefix(v,h,k,data.SPEC[tag][3])
    save(file(tag,k,"observed"),packet=a)


def reference(v,h,k,case):
    carry,obs,first,post=prefix(v,h,k,case)
    n=len(obs)
    # Universal suffix options. Their ordering is fixed without the scoring object.
    suffix=action.menu(1,t.zeros(1)).numpy()
    offsets=np.broadcast_to(suffix,(n*10,17,16))
    target=np.repeat(v["ref"][:,4:],10,axis=0)
    noise=expand(h["noise"][:,4:])
    z=expand(h["z"])
    past=expand(h["past"])
    prior=first.reshape(n*10,4,13)
    parts=[]
    for j in range(0,17,4):
        choices=offsets[:,j:j+4]
        count=choices.shape[1]
        y,_=teacher39.walk(k,z,164,carry,target,noise,choices)
        recorded=np.concatenate([y[...,:11],np.zeros((*y.shape[:-1],2))],axis=-1)
        start=np.broadcast_to(prior[:,None],(len(prior),count,4,13))
        trace=np.concatenate([start,recorded],axis=2)
        assert (trace[:,:,4,0]==trace[:,:1,4,0]).all()
        a=np.repeat(v["ref"],10,axis=0).astype("d")
        full=sim.costs(trace,a,past)
        for i in range(count):
            np.testing.assert_allclose(audit.recompute(trace[:,i],past,a),full[:,i],rtol=0.,atol=1.e-9)
        q=trace[...,4]-a[:,None]
        fast=np.sqrt(np.mean(q[:,:,:4]**2,-1))*1000.
        rest=np.sqrt(np.mean(q[:,:,4:]**2,-1))*1000.
        np.testing.assert_allclose((fast**2+4.*rest**2)/5.,full[:,:,0]**2,atol=1.e-8,rtol=1.e-12)
        actions=trace[...,0]
        parts.append(dict(cost=shape(full,n),prefix=shape(fast,n),suffix=shape(rest,n),
             commands=shape(actions,n)))
    result={key:np.concatenate([r[key]for r in parts],axis=3)for key in parts[0]}
    result.update(observed=obs,posterior=post,delay=h["delay"])
    if case in ("stationary",):
        for name in ("cost","commands"):
            assert np.array_equal(result[name][:,0],result[name][:,1])
    return result


def targets(tag,k):
    return [file(tag,k,"true"),file(tag,k,"true").with_suffix(".json")]


def run(tag,k):
    assert tag in TAGS
    pre=action.fetch(tag,k)
    v,h=[profile(data.view(tag,x),KIND.index(k))for x in (False,True)]
    y=reference(v,h,k,data.SPEC[tag][3])
    np.testing.assert_array_equal(y.pop("observed"),load(file(tag,k,"observed"))["packet"])
    assert pre["chosen"].shape==(512,9)
    f,r=targets(tag,k)
    save(f,**y)
    write(r,dict(sha=sha(f),applied=sha(file(tag,k,"observed")),locked=sha(action.SCREEN/"locked.json"),
           code=signed(__file__,teacher39.__file__,audit.__file__)))
    print(tag,k,len(y["posterior"]),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        for i,k in enumerate(KIND):
            v,h=[profile(data.view(data.PILOT,x),i)for x in (False,True)]
            y=reference(v,h,k,"load")
            print(k,{key:a.shape for key,a in y.items()},flush=True)
    elif sys.argv[1]=="observe":
        observe(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
