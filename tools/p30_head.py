"""Disjoint action-value and downside readout. No plant parameter is updated."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from p19_bench import digest,store_json
from p26_train import configure
from p26_model import SEEDS
from p30_features import TRAIN,CAL,TEST,CODE as BASE,data

HEADS=("full","no_sens","vote_only")
# Primary rule is risk. The calibrator is fit for each seed and view only on CAL.
LEARNED=("value","risk","no_sens","vote_only")
STEP=1024
CODE={**BASE,Path(__file__).name:digest(Path(__file__))}
NAMES=["vote","joint","blend","fixed","value","risk","no_sens","vote_only","shuffled",
       "same_value","same_margin","same_spread"]


def source(t,panels):
    return [digest(t/"cache"/f"{k}_{j:04d}.json") for k in panels for j in range(0,256,32)]


def encode(x,mode,shift=False):
    v=x.copy()
    if mode=="no_sens":v[:,:,44:]=0.
    elif mode=="vote_only":v[:,:,22:44]=0.
    if shift:v[:,:,44:]=np.roll(v[:,:,44:],1,axis=1)
    a=x[:,:,0].argmin(1)
    z=np.arcsinh(v)
    rel=z-z[np.arange(len(z)),a,None]
    diff=np.arcsinh(v[:,:,22:44]-v[:,:,:22]) if mode!="vote_only" else np.zeros_like(z[:,:,:22])
    return np.concatenate([z,rel,diff],-1),a


def model():
    return nn.Sequential(nn.Linear(142,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))


def fit(t,s,mode,x,c,importance):
    configure(s)
    f=t/"private/heads"/f"{mode}_{s}.pt"
    assert not f.exists()
    z,a=encode(x,mode)
    mu=z.mean((0,1));sd=z.std((0,1)).clip(.03)
    features=torch.tensor(((z-mu)/sd).clip(-6,6),dtype=torch.float32)
    y=torch.tensor(c-c[np.arange(len(c)),a,None],dtype=torch.float32)
    nominal=torch.tensor(x[:,:,1],dtype=torch.float32)
    # Error shape scale comes from forecasts only. Preserve an explicit direct path.
    scale=torch.tensor(1.+np.minimum(x[:,:,5],10.),dtype=torch.float32)
    mask=torch.arange(7)[None]!=torch.tensor(a)[:,None]
    net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.015)
    gen=torch.Generator().manual_seed(30120+s)
    trace=[]
    for step in range(STEP):
        ix=torch.multinomial(importance,96,replacement=True,generator=gen)
        pred=net(features[ix]);margin=nominal[ix]
        target=y[ix]
        weight=mask[ix]/(1.+margin/3.)
        val=F.smooth_l1_loss(pred[...,0],((target-margin)/scale[ix]).clamp(-12.,12.),beta=.7,reduction="none")
        harm=F.smooth_l1_loss(F.softplus(pred[...,1]),torch.log1p(target.relu()),beta=.4,reduction="none")
        severe=F.binary_cross_entropy_with_logits(pred[...,2],(target>1.).float(),reduction="none")
        loss=((val+.5*harm+.25*severe)*weight).sum()/weight.sum()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (step+1)%128==0:trace.append([step+1,loss.item()])
    torch.save(dict(net=net.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd)),f)
    rec=dict(seed=s,mode=mode,sha=digest(f),trace=trace,parameters=sum(u.numel() for u in net.parameters()))
    print(s,mode,trace[-1],flush=True)
    return (net.eval(),mu,sd),rec


def load(t,meta,seed):
    nets={}
    for name in HEADS:
        path=t/"private/heads"/f"{name}_{seed}.pt"
        record=next(v for v in meta["models"] if v["mode"]==name and v["seed"]==seed)
        assert record["sha"]==digest(path)
        a=torch.load(path,weights_only=True,map_location="cpu")
        n=model()
        n.load_state_dict(a["net"]);n.eval()
        nets[name]=(n,a["mu"].numpy(),a["sd"].numpy())
    return nets


@torch.inference_mode()
def scores(x,nets):
    result={}
    for k in (*HEADS,"shuffled"):
        mode=k if k!="shuffled" else "full"
        n,m,v=nets[mode]
        z,a=encode(x,mode,k=="shuffled")
        h=n(torch.tensor(((z-m)/v).clip(-6,6),dtype=torch.float32))
        estimate=x[:,:,1]+h[...,0].numpy()*(1.+np.minimum(x[:,:,5],10.))
        harm=np.expm1(F.softplus(h[...,1]).numpy().clip(0,4))
        severe=h[...,2].sigmoid().numpy()
        risk=estimate+.40*harm+1.5*severe
        if k=="full":
            result.update(value=estimate,risk=risk)
        else:result[k]=risk
    for values in result.values():values[np.arange(len(a)),a]=np.inf
    return a,result


def candidate(x,nets):
    a,groups=scores(x,nets)
    out={}
    for k,v in groups.items():
        j=v.argmin(1)
        out[k]=(j,v[np.arange(len(j)),j])
    return a,out


def calibrate(x,y,nets):
    a,groups=candidate(x,nets)
    i=np.arange(len(a))
    rules={}
    for name in LEARNED:
        k,score=groups[name]
        delta=y[i,k]-y[i,a]
        sweep=[]
        for q in (0.,.005,.01,.02,.04,.08):
            cut=min(0.,float(np.quantile(score,q))) if q else -1.e8
            change=score<cut
            gap=np.where(change,delta,0.)
            # Penalize positive cost, retaining no change as a genuine option.
            objective=(gap+.25*gap.clip(0.)+.15*(gap-1.).clip(0.)).mean()
            sweep.append(dict(q=q,cut=cut,n=int(change.sum()),gap=gap.mean(),objective=objective))
        best=min(sweep,key=lambda v:v["objective"])
        rules[name]=dict(cut=best["cut"],q=best["q"],grid=sweep)
    return rules


def choose(x,nets,rules,quota=True):
    ix=np.arange(len(x))
    a,cand=candidate(x,nets)
    base=x[:,:,0]
    b=x[:,:,22].argmin(1)
    picks=[a,b,(x[:,:,0]+x[:,:,22]).argmin(1),
           np.where(x[ix,a,22]-x[ix,b,22]>.5,b,a)]
    for k in (*LEARNED,"shuffled"):
        j,score=cand[k];cut=rules["risk" if k=="shuffled" else k]["cut"]
        picks.append(np.where(score<cut,j,a))
    if quota:
        amt=int(np.sum(a!=picks[5]))
        # Match only the number of decisions. All rows here are diagnostic batch rankings.
        for val in (None,base,x[:,:,1]/(x[:,:,5]+.1)):
            if val is None:j,rank=cand["value"]
            else:
                score=val.copy();score[ix,a]=np.inf
                j=score.argmin(1);rank=score[ix,j]
            ids=np.argsort(rank,kind="stable")[:amt]
            y=a.copy();y[ids]=j[ids]
            assert (a!=y).sum()==amt
            picks.append(y)
    return np.stack(picks),cand


def train_seed(args):
    t,sid=args
    s=SEEDS[sid]
    panels={k:data(t,k) for k in TRAIN+CAL}
    def pair(keys):
        return (np.concatenate([panels[k]["feat"][sid] for k in keys]),
                np.concatenate([panels[k]["actual"] for k in keys]))
    x,c=pair(TRAIN)
    # The two views of the first training root share parents.
    weights=torch.tensor(np.repeat([.5,.5,1.,1.,1.],2048),dtype=torch.float64)
    nets={};meta=[]
    for k in HEADS:
        nets[k],rec=fit(t,s,k,x,c,weights)
        meta.append(rec)
    rules={v:calibrate(*pair([k for k in CAL if k.endswith(v)]),nets) for v in ("dense","coarse")}
    print(s,{view:{k:r["q"] for k,r in group.items()} for view,group in rules.items()},flush=True)
    return meta,rules


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("t",type=Path)
    a=p.parse_args()
    assert not {k.split("_")[0] for k in TRAIN}&{k.split("_")[0] for k in CAL}
    (a.t/"private/heads").mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as workers:r=list(workers.map(train_seed,[(a.t,j) for j in range(3)]))
    store_json(a.t/"private/decision.json",dict(models=sum([v[0] for v in r],[]),rules=[v[1] for v in r],
             code=CODE,seeds=list(SEEDS),methods=NAMES,train=TRAIN,cal=CAL,inputs=source(a.t,TRAIN+CAL)))
    print("PASS frozen decision models")
