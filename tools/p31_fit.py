"""Train separate one-step, multi-step and no-dispersion heads on reached simulator states."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from p26_train import configure
from p26_model import SEEDS
from p19_bench import digest,store_json
from p31_data import data,CODE as DATA,OLD

MODES=("three","one","blind")
STEPS=1024
CODE={**DATA,Path(__file__).name:digest(Path(__file__))}
CUTS=(0.,.005,.01,.025,.05,.1,.2,.4,1.)


def flatten(d):
    return (d["x"].reshape(-1,7,24).astype(float),d["base"].reshape(-1).astype(int),
            d["target"].reshape(-1,7,8).astype(float))


def features(v,a,mode):
    x=np.arcsinh(v)
    if mode=="blind":
        x=x.copy()
        x[:,:,[10,11,12,17,18,19,20,21,22,23]]=0.
    return np.concatenate([x,x-x[np.arange(len(a)),a,None]],axis=2)


def network():
    return nn.Sequential(nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3))


def gap(v,a):
    return v-v[np.arange(len(a)),a,None]


def fit(u,train,s,mode):
    configure(s)
    x,a,target=flatten(train)
    y=gap(target[:,:,0 if mode=="one" else 2],a)
    raw=features(x,a,mode)
    mu=raw.mean((0,1));sigma=raw.std((0,1)).clip(.03)
    xx=torch.tensor(((raw-mu)/sigma).clip(-6.,6.),dtype=torch.float32)
    label=torch.tensor(y,dtype=torch.float32)
    known=torch.tensor(gap(x[:,:,0],a),dtype=torch.float32)
    valid=torch.tensor(np.arange(7)[None]!=a[:,None])
    model=network()
    rng=torch.Generator().manual_seed(s+112233)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
    path=u/"private"/f"{mode}_{s}.pt"
    assert not path.exists()
    trace=[]
    for step in range(STEPS):
        i=torch.randint(len(a),(96,),generator=rng)
        p=model(xx[i])
        # Positive gap is a loss relative to the frozen multi-objective reference.
        d=label[i];drift=known[i]
        w=valid[i]/(1.+drift.clamp_min(0.)/4.)
        val=F.smooth_l1_loss(p[...,0],((d-drift)/2.5).clip(-12.,12.),beta=.5,reduction="none")
        harm=F.smooth_l1_loss(F.softplus(p[...,1]),torch.log1p(d.relu()),beta=.5,reduction="none")
        severe=F.binary_cross_entropy_with_logits(p[...,2],(d>1.).float(),reduction="none")
        loss=((val+.45*harm+.25*severe)*w).sum()/w.sum()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        if (step+1)%128==0:trace.append([step+1,loss.item()])
    torch.save(dict(mu=torch.tensor(mu),sigma=torch.tensor(sigma),net=model.state_dict(),trace=trace,
                    step=STEPS,seed=s,mode=mode,optimizer=optimizer.state_dict()),path)
    return dict(seed=s,mode=mode,steps=STEPS,curve=trace,sha=digest(path),
                parameters=sum(v.numel() for v in model.parameters()))


def load(u,r):
    path=u/"private"/f"{r['mode']}_{r['seed']}.pt"
    assert digest(path)==r["sha"]
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["trace"]==r["curve"] and ck["step"]==STEPS
    assert all(int(t["step"])==STEPS for t in ck["optimizer"]["state"].values())
    n=network().double()
    n.load_state_dict(ck["net"])
    return n.eval(),ck["mu"].numpy(),ck["sigma"].numpy()


def packed(net):
    n,mu,sd=net
    out=np.concatenate([mu,sd,*[p.detach().numpy().ravel() for p in n.parameters()]])
    assert len(out)==48*2+48*32+32+32*3+3 and np.isfinite(out).all()
    return np.ascontiguousarray(out,dtype=float)


@torch.inference_mode()
def scores(net,x,a,k):
    m,mu,sd=net
    z=((features(x,a,k)-mu)/sd).clip(-6.,6.)
    val=m(torch.from_numpy(z)).numpy()
    expected=gap(x[:,:,0],a)+2.5*val[...,0]
    harm=np.minimum(30.,np.maximum(0.,np.exp(val[...,1])))
    # exp(softplus(z))-1 = exp(z).
    risk=expected+.35*harm+1./(1.+np.exp(-val[...,2]))
    for v in (expected,risk):v[np.arange(len(a)),a]=np.inf
    def best(arr):
        j=arr.argmin(1)
        return j,arr[np.arange(len(a)),j]
    return best(expected),best(risk)


def calibrate(net,d,k):
    x,a,target=flatten(d)
    (_, _),(j,s)=scores(net,x,a,k)
    yy=gap(target[:,:,2],a)[np.arange(len(a)),j]
    rows=[]
    for q in CUTS:
        cut=-1.e6 if not q else min(0.,float(np.quantile(s,q)))
        change=s<cut
        delta=np.where(change,yy,0.)
        obj=delta+.15*np.maximum(delta-1.,0.)
        rows.append(dict(fraction=q,cut=cut,changed=int(change.sum()),delta=delta.mean(),
                         objective=obj.mean(),harm1=int((delta>1.).sum()),gain1=int((delta< -1.).sum())))
    chosen=min(rows,key=lambda r:r["objective"])
    return dict(cut=chosen["cut"],fraction=chosen["fraction"],grid=rows)


def run(job):
    u,seed=job
    train=[data(u,k) for k in OLD[:2]]
    train={k:np.concatenate([z[k] for z in train]) for k in train[0]}
    cal=data(u,"cal")
    receipts=[]
    for k in MODES:
        r=fit(u,train,seed,k)
        r["cal"]=calibrate(load(u,r),cal,k)
        receipts.append(r)
        print(seed,k,r["cal"]["fraction"],r["cal"]["cut"],flush=True)
    return receipts


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("u",type=Path);a=p.parse_args()
    with ProcessPoolExecutor(3) as pool:result=list(pool.map(run,[(a.u,s) for s in SEEDS]))
    rec=dict(code=CODE,models=sum(result,[]),seeds=list(SEEDS),train=[30122105,30122106],cal=30122107,
             diagnostics=30122108,inputs=[digest(a.u/"cache"/f"labels_{k}_{j:04d}.json") for k in OLD for j in range(0,256,32)])
    store_json(a.u/"private/policy.json",rec)
    print("PASS 9 fitted heads and calibration")
