"""The observed and masked decisions share a four-command prefix and differ only in new sensor inputs."""
from base39 import *
import torch as t
import probe_screen39 as screen
import probe_truth39 as sim
from probe_data39 import KIND,TAGS,ROOT,PILOT,view,u
from probe_screen39 import fc,ctrl,core,laws,tensor,legal,profile

DECISION=ROOT/"requests"
DECISION.mkdir(exist_ok=True)


def sources():
    return signed(__file__,screen.__file__,ctrl.__file__,core.__file__,sim.__file__)


def duplicate(state,k):
    b=ctrl.Stream("joint",state.model)
    b.count=state.count
    b.fit=np.repeat(state.fit,k,axis=0)
    b.hidden=state.hidden.repeat_interleave(k,dim=1)
    b.carried=tuple(x.repeat_interleave(k,0)for x in state.carried)
    b.proposal=tuple(x.repeat_interleave(k,0)for x in state.proposal)
    return b


@t.inference_mode()
def options(net,v,predicted,actual,check=False):
    n=len(v["cmd"])
    assert predicted.shape==(n,5,4,3) and actual.shape==(n,2,5,4,3)
    snap=ctrl.Stream("joint",net)
    history=legal(v)
    snap.observe(history)
    # Each arm has five prefix options. One copy receives a virtual packet instead of the new observation.
    packets=np.stack([np.broadcast_to(predicted[:,None],actual.shape),actual],3).reshape(n*20,4,3)
    choice=np.repeat(v["plans"][:,None],2,axis=1)
    issued=np.repeat(choice[:,:,:,None],2,axis=3).reshape(n*20,4)
    prior={k:np.repeat(x,20,axis=0)for k,x in history.items()}
    prior["cmd"]=np.column_stack([prior["cmd"],issued])
    prior["packet"]=np.concatenate([prior["packet"],packets],1)
    updated=duplicate(snap,20)
    updated.observe(prior,check=check)
    target=tensor(np.repeat(v["ref"][:,4:],20,axis=0))
    actions=screen.menu(n*20,target)
    path=net.roll(updated.state,updated.last,updated.measured,target,actions,
                     laws.config((laws.CONTINUE,)*17,target.device))
    d,logits,_=net.assess(updated.state,path,target,actions)
    a,b=d.cpu().numpy(),logits[...,0].sigmoid().cpu().numpy()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    ret=dict(delta=a.reshape(n,2,5,2,17,9),risk=b.reshape(n,2,5,2,17),
             inertia=(updated.state[0]*updated.state[1][...,8]).sum(1).reshape(n,2,5,2).cpu().numpy())
    for q in ret.values():
        np.testing.assert_array_equal(q[:,0,:,0],q[:,1,:,0])
    if check:
        assert t.equal(path[:,:,:,:1],path[:,:1,:,:1].expand_as(path[:,:,:,:1]))
        assert t.equal(actions[:,0],actions[:,1])
        assert t.equal(d[:,0],d[:,1])
    return ret


def query(models,tag,k,x,records,actual,check=False):
    seeds=u.assign(tag)[::2][:len(x["cmd"])]
    out={}
    for seed,model in models.items():
        ix=np.flatnonzero(seeds==seed)
        for block in range(0,len(ix),64):
            batch=ix[block:block+64]
            data=options(model,fc.subset(x,batch),records["nominal"][batch],actual[batch],check)
            for key,a in data.items():
                if key not in out:
                    out[key]=np.empty((len(seeds),*a.shape[1:]),a.dtype)
                out[key][batch]=a
    if tag in ("probe_stationary","probe_late"):
        for key,a in out.items():
            np.testing.assert_array_equal(a[:,0],a[:,1])
    return out


def file(tag,k):
    return DECISION/f"{tag}_{k}.npz"


def run(tag,k):
    fc.setup()
    net={s:fc.network("joint",s)for s in SEEDS}
    x=profile(view(tag),KIND.index(k))
    pre=screen.fetch(tag,k)
    path=sim.file(tag,k,"observed")
    a=query(net,tag,k,x,pre,load(path)["packet"])
    f=file(tag,k)
    save(f,**a)
    write(f.with_suffix(".json"),dict(sha=sha(f),pre=sha(screen.file(tag,k)),actual=sha(path),version=sources()))
    print(tag,k,a["risk"].shape,flush=True)


def lock():
    rows={}
    for tag in TAGS:
        for k in KIND:
            f=file(tag,k)
            r=f.with_suffix(".json")
            assert read(r)==dict(sha=sha(f),pre=sha(screen.file(tag,k)),actual=sha(sim.file(tag,k,"observed")),
                       version=sources())
            rows[r.name]=sha(r)
    write(DECISION/"locked.json",dict(files=rows,pre=sha(screen.SCREEN/"locked.json"),fit=sha(core.MODELS/"locked.json")))


def pilot():
    fc.setup()
    model=fc.network("joint",6101,True)
    v,h=[profile(view(PILOT,gold),1)for gold in (False,True)]
    pre=screen.screen(model,v)
    _,actual,_,_=sim.prefix(v,h,"unknown","load")
    a=options(model,fc.subset(v,slice(0,16)),pre["nominal"][:16],actual[:16],True)
    alt=actual[:16].copy()
    alt[...,0]+=.012
    b=options(model,fc.subset(v,slice(0,16)),pre["nominal"][:16],alt)
    for k in a:
        np.testing.assert_array_equal(a[k][:,:,:,0],b[k][:,:,:,0])
    assert not np.array_equal(a["delta"][:,:,:,1],b["delta"][:,:,:,1])
    write(ROOT/"pilot.json",dict(masked=16*2*5,source=sources(),screen=sha(screen.__file__)))
    print("mask",a["delta"].shape,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="lock":
        lock()
    else:
        run(*sys.argv[1:])
