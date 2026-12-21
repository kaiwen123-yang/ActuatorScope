"""Estimate relative switching cost and downside using P27 developer cohorts only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from p19_bench import digest,store_json
from p26_train import configure
from p28_eval import PANELS,SEEDS

STEP=768
QUOTA=41
METHODS=["stay","expected","risk","margin41","disagree41","expected41","risk41","shift41","no_probe41"]
FOLDER=Path(__file__).resolve().parents[1]/"results"
CODE={k:digest(Path(__file__).with_name(k)) for k in ("p28_eval.py","p28_value.py")}


def data(b,panel,idx):
    f=b/"cache"/f"risk_{panel}.npz"
    assert digest(f)==json.loads((b/"export/p28_world.json").read_text())["risk"][panel]
    with np.load(f,allow_pickle=False) as z:
        x=z["feat"][idx];c=z["actual"]
    assert x.shape==(2048,7,35) and c.shape==(2048,7)
    assert np.isfinite(x).all() and np.isfinite(c).all()
    return x,c


def encode(x,no_probe=False,shift=False):
    # First two channels are nominal cost and its margin. The selected anchor
    # is per-history vote, not necessarily the fixed action zero.
    a=x[:,:,0].argmin(1)
    z=x.copy()
    if shift:z[:,:,12:28]=np.roll(z[:,:,12:28],1,axis=1)
    if no_probe:z[:,:,12:28]=0.
    z=np.arcsinh(z)
    rel=z-z[np.arange(len(z)),a,None]
    return np.concatenate([z,rel],-1),a


def network():
    return nn.Sequential(nn.Linear(70,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,3))


def train(b,i,no_probe):
    s=SEEDS[i]
    configure(s)
    data0=[data(b,k,i) for k in PANELS[:2]]
    x=np.concatenate([w[0] for w in data0])
    c=np.concatenate([w[1] for w in data0])
    z,a=encode(x,no_probe)
    gap=c-c[np.arange(len(c)),a,None]
    mu=z.mean((0,1));sd=z.std((0,1)).clip(.03)
    u=torch.tensor(np.clip((z-mu)/sd,-6,6),dtype=torch.float32)
    # Preserve the known vote margin as a direct term. Predict its error and
    # expected loss on changing, giving close contests more weight.
    y=torch.tensor(gap,dtype=torch.float32)
    baseline=torch.tensor(x[:,:,1],dtype=torch.float32)
    mask=torch.arange(7)[None]!=torch.tensor(a)[:,None]
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    rng=torch.Generator().manual_seed(8800+s)
    trace=[]
    for j in range(STEP):
        t=torch.randint(len(u),(64,),generator=rng)
        p=net(u[t])
        v=baseline[t]
        w=((1.+v/4.).reciprocal()*mask[t])
        target=y[t]
        delta=(target-v).clamp(-30.,30.)
        vloss=F.smooth_l1_loss(p[...,0],delta,beta=1.,reduction="none")
        harm=F.smooth_l1_loss(F.softplus(p[...,1]),torch.log1p(target.relu()),reduction="none")
        prob=F.binary_cross_entropy_with_logits(p[...,2],(target>1.).float(),reduction="none")
        loss=((vloss+harm+.3*prob)*w).sum()/w.sum()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (j+1)%128==0:trace.append([j+1,loss.item()])
    f=b/"private/value"/f"{s}_{int(no_probe)}.pt"
    assert not f.exists()
    torch.save(dict(net=net.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd)),f)
    return (net.eval(),mu,sd),dict(seed=s,without_sensitivity=no_probe,trace=trace,sha=digest(f))


@torch.inference_mode()
def score(net,x,blank=False,shift=False):
    z,a=encode(x,blank,shift)
    model,mu,sd=net
    u=torch.tensor(((z-mu)/sd).clip(-6.,6.),dtype=torch.float32)
    p=model(u)
    corrected=x[:,:,1]+p[...,0].numpy()
    downside=np.expm1(F.softplus(p[...,1]).numpy().clip(0,4))
    risk=corrected+.5*downside+2.*p[...,2].sigmoid().numpy()
    return corrected,risk


def proposals(x,net,plain):
    a=x[:,:,0].argmin(1)
    m,r=score(net,x)
    scores=[x[:,:,1],x[:,:,2]/(x[:,:,3]+.1),m,r,score(net,x,shift=True)[1],score(plain,x,blank=True)[1]]
    results=[]
    for s in scores:
        pred=s.copy()
        pred[np.arange(len(pred)),a]=np.inf
        j=pred.argmin(1)
        results.append((j,pred[np.arange(len(x)),j]))
    return a,results


def calibrate(x,c,nets):
    a,models=proposals(x,*nets)
    out=[]
    for j,val in models[2:4]:
        delta=c[np.arange(len(x)),j]-c[np.arange(len(x)),a]
        cuts=[float(val.min()-1.)]+[float(np.sort(val)[k-1]) for k in (10,20,41,82,102)]
        table=[]
        for cut in cuts:
            v=np.where(val<=cut,delta,0.)
            # No switch is a real candidate. Penalize positive excess, not errors already present.
            table.append([cut,int((val<=cut).sum()),v.mean(),v.max(),(v+.25*np.maximum(v,0.)).mean()])
        best=min(range(len(table)),key=lambda i:table[i][-1])
        out.append(dict(cut=cuts[best],index=best,sweep=table))
    return out


def decide(x,nets,limits):
    a,props=proposals(x,*nets)
    picks=[a]
    for (j,val),rule in zip(props[2:4],limits):
        picks.append(np.where(val<=rule["cut"],j,a))
    # Batch sorting is an offline matched-rate test, not a controller.
    for j,val in props:
        k=np.argsort(val,kind="stable")[:QUOTA]
        new=a.copy();new[k]=j[k]
        assert np.sum(new!=a)==QUOTA
        picks.append(new)
    return np.stack(picks)


def run(job):
    b,i=job
    fit,full=train(b,i,False);abl,control=train(b,i,True)
    nets=(fit,abl)
    rules=[calibrate(*data(b,k,i),nets) for k in PANELS[2:4]]
    picks=[];actual=[]
    for j,view in enumerate(PANELS[4:]):
        x,c=data(b,view,i)
        plan=decide(x,nets,rules[j%2])
        order=np.array([6,1,3,4,2,5,0])
        for old,new in zip(score(fit,x[:16]),score(fit,x[:16,order])):
            np.testing.assert_allclose(old[:,order],new,atol=2.e-6)
        picks.append(plan)
        actual.append(c)
    print(SEEDS[i],"calibration counts",[[t["sweep"][t["index"]][1] for t in r] for r in rules],flush=True)
    return np.stack(picks),np.stack(actual),[full,control],rules


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("b",type=Path)
    b=p.parse_args().b
    (b/"private/value").mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:parts=list(pool.map(run,[(b,j) for j in range(3)]))
    for r in parts[1:]:np.testing.assert_array_equal(parts[0][1],r[1])
    for i in (0,2):np.testing.assert_array_equal(parts[0][1][i],parts[0][1][i+1])
    path=b/"export/p28_value.npz"
    assert not path.exists()
    np.savez_compressed(path,picks=np.stack([r[0] for r in parts],axis=1).astype("u1"),
                       actual=parts[0][1][::2])
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=CODE,hardware=False,quota=QUOTA,
        methods=METHODS,train=27122101,calibrate=27122103,panels=PANELS[4:],seeds=list(SEEDS),
        models=sum([r[2] for r in parts],[]),rules=[r[3] for r in parts],source=digest(b/"export/p28_world.json")))
    print("PASS value and downside scores")
