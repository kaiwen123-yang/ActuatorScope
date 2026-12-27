"""Frozen estimates, own-feedback distributions and actions. This module consumes no evaluation truth."""
from base39 import *
import torch as t
import alias_features39 as features
import alias_model39 as model
import alias_labels39 as labels
from alias_data39 import F,TEST,PILOT,CUTS,PHASE
from alias_train39 import flatten
from latent_predict38 import tensor,setup

MODELS=(*model.METHODS,"original")
PAIRS=tuple((m,s)for m in MODELS for s in SEEDS)
ROOT=F/"pred"
LOCK=ROOT/"locked.json"


def files(m,s):
    return [ROOT/(tag+"_"+m+"_"+str(s)+".npz")for tag in TEST]+[ROOT/f"seal_{m}_{s}.json"]


def select(delta):
    assert delta.size(1)==17 and delta.size(2)==9
    good=(delta[:,:,0]>.01)&(delta[:,:,1:]<=1.e-7).all(-1)
    good[:,0]=True
    rank=t.where(good,delta[:,:,0],-t.inf)
    rank[:,0]=0.
    return rank.argmax(1),good


def forecast(m,net,visible,plans):
    z=visible[0]
    if m=="original":
        y,cost,delta=model.frozen(visible,plans)
        ext=z[:,23]
        q=z[:,2]
        mass=t.ones_like(ext[:,None])
        seq=y[:,:,None]
        diagnostic={}
    else:
        p,_,rho,fast,mass,seq,y,cost,delta=net(visible,plans)
        ext=p[:,0]*rho
        q=fast[:,2]
        diagnostic=dict(prob=p[:,0],amplitude=rho,friction=p[:,1]*rho)
    selected,good=select(delta)
    assert t.equal(seq[:,0],seq[:,1])
    assert t.equal(seq[:,:1,:,0].expand_as(seq[:,:,:,0]),seq[:,:,:,0])
    return dict(mechanics=seq[...,4:7],weights=mass,expected=cost,choice=selected,eligible=good,
        external=ext,q=q,**diagnostic)


def rearrange(a):
    return a.reshape(-1,3,2,*a.shape[1:]).transpose((1,0,2,*range(3,a.ndim+2))).reshape(3,-1,*a.shape[1:])


@t.inference_mode()
def infer(m,net,arrays):
    n=arrays["state"].shape[1]
    assert set(arrays)==set(model.VISIBLE)
    v=tuple(flatten(x)for x in model.features(arrays))
    actions=tensor(labels.menu())
    results=[]
    for j in range(0,3*n,192):
        x=[tensor(a[j:j+192])for a in v]
        plans=actions[None].expand(len(x[0]),-1,-1).contiguous()
        pack=forecast(m,net,x,plans)
        results.append({k:a.cpu().numpy()for k,a in pack.items()})
    merged={k:rearrange(np.concatenate([a[k]for a in results]))for k in results[0]}
    for k,a in merged.items():
        assert len(a)==3 and a.shape[1]==n and np.isfinite(a).all()
    # Only quantities computed from visible information are used to check equal predictions.
    same=np.ones((3,n//2),bool)
    for a in arrays.values():
        same&=(a[:,::2]==a[:,1::2]).reshape(3,n//2,-1).all(2)
    for key,a in merged.items():
        np.testing.assert_array_equal(a[:,::2][same],a[:,1::2][same])
    return merged


def signature(m,s):
    q=read(F/"state/fitted.json")
    weight=features.signature(s)["base"]
    if m!="original":
        _,_,r=model.files(m,s)
        assert q["weights"][r.stem]==sha(r)
        weight=read(r)["weight"]
    return dict(source=signed(__file__,model.__file__,labels.__file__,features.__file__),
          weight=weight,state=sha(features.manifest(s)),training=sha(F/"state/fitted.json"))


def run(m,s):
    setup()
    sig=signature(m,s)
    net=None if m=="original"else model.fetch(m,s)
    records={}
    for tag,f in zip(TEST,files(m,s)[:-1],strict=True):
        x=features.load_features(tag,s)
        out=infer(m,net,x)
        save(f,**out)
        records[tag]=sha(f)
        print(m,s,tag,len(out["external"][0]),flush=True)
    assert sig==signature(m,s)
    write(files(m,s)[-1],dict(signature=sig,model=m,seed=s,rows=records))


def lock():
    seals={}
    for m,s in PAIRS:
        *paths,stamp=files(m,s)
        receipts=read(stamp)
        assert signature(m,s)==receipts["signature"]
        for k,f in zip(TEST,paths,strict=True):
            assert sha(f)==receipts["rows"][k]
        seals[stamp.name]=sha(stamp)
    assert len(seals)==27
    write(LOCK,dict(seals=seals,source=sha(__file__),split=sha(F/"state/split.json"),
        inputs=sha(F/"state/fitted.json"),cuts=PHASE,models=len(MODELS),plans=17))
    print("frozen",len(seals),flush=True)


def load_locked(m,s,tag):
    *models,r=files(m,s)
    assert read(LOCK)["seals"][r.name]==sha(r)
    f=models[TEST.index(tag)]
    assert read(r)["rows"][tag]==sha(f)
    return load(f)


def pilot():
    setup()
    t.manual_seed(6139)
    x=features.load_features(PILOT,6101)
    for name in MODELS:
        net=model.Model(name).cuda().eval() if name!="original"else None
        y=infer(name,net,x)
        assert y["mechanics"].shape[:3]==(3,128,17)
        print(name,y["mechanics"].shape,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="lock":
        lock()
    else:
        run(sys.argv[1],int(sys.argv[2]))
