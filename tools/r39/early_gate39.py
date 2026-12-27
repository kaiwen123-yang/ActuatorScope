"""Rank incremental qualified improvement per predicted risk, using only the first legal decision."""
from base39 import *
import torch as t
from torch import nn
from torch.nn import functional as fn
import early_data39 as data
import early_features39 as features
import delayed_run39 as previous
from early_data39 import D,PILOT,SPEC,TRAIN
from early_features39 import FAST,SCHEDULE
from latent_train38 import save_torch

MODES=("stress","local","unpaired","simple","lottery")
FIT=MODES[:3]
UPPER=(.01,.025,.05,.10,.15,.20,.30,.45)
SIZE=256
STEPS=1536
GATE=D/"locks/gates.json"


def source():
    return {**features.sources(),**signed(__file__,previous.__file__)}


def net(width):
    return nn.Sequential(nn.Linear(width,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,6))


def fixed():
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)


def array(ds):
    return {k:v.reshape(-1,*v.shape[2:])for k,v in ds.items()}


def matrix(raw,mode):
    x=raw["basic"]
    f=raw["stress"]
    return np.column_stack([x,f if mode!="local"else np.zeros_like(f)]).astype("d")


def outcome(tag):
    assert tag in TRAIN
    value=[]
    fail=[]
    origin=[]
    for k in SCHEDULE:
        stored=previous.get("loop",k,tag)
        x=stored["change"][:2].reshape(-1,13)
        bad=(x[:,1:]>1.e-7).any(-1)
        value.append(np.where(bad,0.,x[:,0]))
        fail.append(bad)
        origin.append(stored["choice"][:2,:,0].reshape(-1))
    v=np.column_stack(value)
    return v[:,1:]-v[:,:1],np.column_stack(fail)[:,1:],np.column_stack(origin)[:,1:]


def labels(tag,mode):
    raw=array(features.get(tag))
    x=matrix(raw,mode)
    change,bad,choice=outcome(tag)
    np.testing.assert_array_equal(choice,raw["picks"])
    same=raw["same"]
    np.testing.assert_array_equal(same[::2],same[1::2])
    if mode!="unpaired":
        for q in (change,bad):
            groups=q.reshape(-1,2,3)
            target=groups.any(1)if q.dtype==bool else groups.mean(1)
            q[same]=np.repeat(target,2,axis=0)[same]
        np.testing.assert_array_equal(change[::2][same[::2]],change[1::2][same[::2]])
        np.testing.assert_array_equal(bad[::2][same[::2]],bad[1::2][same[::2]])
    return x,change,bad.astype(float)


def files(mode,seed):
    f=D/"training"/f"{mode}_{seed}.pt"
    return f,f.with_suffix(".json")


def setup(mode,seed):
    assert mode in FIT and seed in SEEDS
    fixed()
    t.manual_seed(seed)


def learn(mode,seed):
    setup(mode,seed)
    x,delta,unsafe=(np.concatenate(a)for a in zip(*(labels(tag,mode)for tag in TRAIN),strict=True))
    assert len(x)==16384
    mu=x.mean(0)
    std=x.std(0).clip(min=1.e-6)
    xt=t.tensor(np.clip((x-mu)/std,-8.,8.),dtype=t.float32)
    yt=t.tensor(delta/2.,dtype=t.float32)
    bt=t.tensor(unsafe,dtype=t.float32)
    model=net(x.shape[1])
    opt=t.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=.00005)
    orders=t.tensor(np.random.default_rng([391723,seed]).integers(0,len(x),(STEPS,SIZE)))
    history=[]
    for j,rows in enumerate(orders):
        opt.zero_grad(set_to_none=True)
        gain,logits=model(xt[rows]).chunk(2,-1)
        reg=fn.mse_loss(gain,yt[rows])
        hazard=fn.binary_cross_entropy_with_logits(logits,bt[rows])
        loss=reg+hazard
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        history.append([float(reg.detach()),float(hazard.detach())])
    f,r=files(mode,seed)
    save_torch(f,dict(weights=model.state_dict(),center=t.tensor(mu),unit=t.tensor(std)))
    write(r,dict(source=source(),method=mode,seed=seed,training={k:sha(features.files(k)[1])for k in TRAIN},
          history=sha(OUT/"state/delayloop.report.json"),columns=x.shape[1],input_rows=len(x),output=sha(f),
          steps=STEPS,start=np.mean(history[:128],0).tolist(),last=np.mean(history[-128:],0).tolist(),
          order=digest(orders.numpy())))
    print(mode,seed,history[-1],flush=True)


@t.inference_mode()
def predict(x,mode,seed):
    f,r=files(mode,seed)
    q=read(r)
    assert q["source"]==source()and q["output"]==sha(f)and q["steps"]==STEPS
    state=t.load(f,map_location="cpu",weights_only=True)
    model=net(x.shape[1])
    model.load_state_dict(state["weights"])
    model.eval()
    z=np.clip((x-state["center"].numpy())/state["unit"].numpy(),-8.,8.)
    # Use the same batch shape for all decisions, so numerically identical inputs share a readout.
    inp=t.tensor(z,dtype=t.float32)
    assert len(inp)%SIZE==0
    value=t.cat([model(batch)for batch in inp.split(SIZE)])
    return 2.*value[:,:3].numpy().astype("d"),value[:,3:].sigmoid().numpy().astype("d")


def score(tag,mode,values):
    raw=array(values)
    k,n=values["same"].shape
    mask=raw["picks"]!=0
    if mode=="lottery":
        # Independent of the measured state; share the same external coin across paired worlds.
        rng=np.random.default_rng([391727,SPEC[tag][0]])
        coin=np.tile(np.repeat(rng.random(n//2),2),k)
        strength=np.where(mask[:,0],coin,0.)
        pick=np.ones_like(coin,dtype="i")
        return strength.reshape(k,n),pick.reshape(k,n)
    if mode=="simple":
        gain=raw["gain"].astype("d")
        risk=raw["local_risk"].astype("d")
    else:
        x=matrix(raw,mode)
        outputs=[predict(x,mode,seed)for seed in SEEDS]
        gain,risk=(np.mean(z,0)for z in zip(*outputs,strict=True))
    merit=np.where(mask&(gain>.01),gain/(.03+risk),0.)
    assert np.isfinite(merit).all()
    return merit.max(1).reshape(k,n),(merit.argmax(1).reshape(k,n)+1).astype("i")


def freeze():
    fixed()
    data0={k:features.get(k)for k in TRAIN}
    rows=[]
    levels={}
    stamps={}
    for mode in MODES:
        if mode in FIT:
            for s in SEEDS:
                r=files(mode,s)[1]
                assert read(r)["source"]==source()
                stamps[r.name]=sha(r)
        x=np.concatenate([score(k,mode,data0[k])[0].ravel()for k in TRAIN])
        thresholds=np.quantile(x,1.-np.array(UPPER))
        levels[mode]=thresholds.tolist()
        for k,z in enumerate(thresholds):
            rows.append(dict(method=mode,tier=k,desired=UPPER[k],cutoff=z,train_rows=len(x),
                    fraction=float((x>z).mean())))
    export(D/"tables/early_thresholds.csv",rows)
    write(GATE,dict(levels=levels,source=source(),signals=stamps,summary=sha(D/"tables/early_thresholds.csv")))
    print(len(rows),flush=True)


def predictions(tag):
    return [D/"choose"/(tag+s)for s in (".npz",".json")]


def apply(tag):
    fixed()
    assert tag not in TRAIN
    meta=read(GATE)
    assert meta["source"]==source() and len(meta["signals"])==9
    obs=features.get(tag)
    chosen=[]
    value=[]
    for mode in MODES:
        z,policy=score(tag,mode,obs)
        use=z[None]>np.array(meta["levels"][mode])[:,None,None]
        result=np.where(use,policy[None],0).astype("i")
        assert not ((result>0)&(obs["picks"].max(-1)[None]==0)).any()
        act=np.take_along_axis(obs["picks"][None],np.maximum(0,result-1)[...,None],axis=-1)[...,0]
        assert not ((result>0)&(act==0)).any()
        chosen.append(result)
        value.append(z)
    decisions=np.stack(chosen)
    same=obs["same"][:,::2]
    np.testing.assert_array_equal(decisions[:,:, :,::2][:,:,same],decisions[:,:, :,1::2][:,:,same])
    f,r=predictions(tag)
    save(f,selected=decisions,scores=np.stack(value))
    write(r,dict(tag=tag,choice=sha(f),features=sha(features.files(tag)[-1]),source=source(),policy=sha(GATE)))
    print(tag,decisions.shape,flush=True)


def get(tag):
    f,r=predictions(tag)
    assert read(r)==dict(tag=tag,choice=sha(f),features=sha(features.files(tag)[-1]),source=source(),policy=sha(GATE))
    return load(f)


if __name__=="__main__":
    task=sys.argv[1]
    if task=="train":
        learn(sys.argv[2],int(sys.argv[3]))
    elif task=="freeze":
        freeze()
    else:
        apply(task)
