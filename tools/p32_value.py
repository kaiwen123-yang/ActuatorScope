"""Learn the value of one first-action replacement with a frozen, executed continuation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from p32_fork import OLD,PERIODS,SEEDS,CODE as SRC,configure,digest,store_json

CODE={**SRC,Path(__file__).name:digest(Path(__file__))}
NAMES=["three","six","whole"]
STEPS=1024
GRID=[0.,.01,.025,.05,.10,.20,.40,1.]


def dataset(v,u,groups):
    row=[];receipts=[]
    for k in groups:
        for j in range(0,256,32):
            for h in PERIODS:
                f=v/"cache"/f"reach_{k}_{j:04d}_{h}.npz"
                m=json.loads(f.with_suffix(".json").read_text())
                assert m==dict(cfg=dict(code=SRC,cohort=k,j=j,period=h,seed=SEEDS[(j//32)%3],
                     source=digest(u/"cache"/f"{k}_{j:04d}.json"),policy=digest(u/"private/policy.json")),sha=digest(f))
                receipts.append(digest(f.with_suffix(".json")))
                with np.load(f,allow_pickle=False) as z:
                    x=z["x"].reshape(-1,7,32).astype(float)
                    a=z["base"].ravel().astype(int)
                    t=z["y"].reshape(-1,7,3).astype(float)
                    assert (x[:,:,28]==h).all() and np.isfinite(t).all() and (a<7).all()
                    parent=j+np.repeat(z["first"]//8,2)
                    np.testing.assert_allclose(t[np.arange(len(a)),a,2],np.repeat(z["actual"],2),atol=3e-5)
                    row.append((x,a,t,parent))
    return (*[np.concatenate([r[i] for r in row]) for i in range(4)],receipts)


def network():
    return nn.Sequential(nn.Linear(64,48),nn.Tanh(),nn.Linear(48,3))


def vector(x,a):
    p=np.arcsinh(x)
    return np.concatenate([p,p-p[np.arange(len(a)),a,None]],2)


def predict(net,x,a):
    model,mu,sd=net
    xx=((vector(x,a)-mu)/sd).clip(-6.,6.)
    with torch.no_grad():pred=model(torch.from_numpy(xx)).numpy()
    # Loss is modelled on a compressed scale; require improvement over the incumbent itself.
    score=pred[...,0]+.22*np.logaddexp(0.,pred[...,1])+.20/(1.+np.exp(-pred[...,2]))
    score[np.arange(len(a)),a]=np.inf
    pick=score.argmin(1)
    return pick,score[np.arange(len(a)),pick]


def packed(net):
    m,mu,sd=net
    y=np.concatenate([mu,sd,*[t.detach().numpy().ravel() for t in m.parameters()]])
    assert len(y)==3395 and np.isfinite(y).all()
    return np.ascontiguousarray(y,dtype=float)


def load(v,rec):
    f=v/"private"/f"value_{rec['name']}_{rec['seed']}.pt"
    assert digest(f)==rec["sha"]
    ck=torch.load(f,weights_only=True,map_location="cpu")
    assert ck["step"]==STEPS and ck["curve"]==rec["curve"] and ck["seed"]==rec["seed"] and ck["name"]==rec["name"]
    assert all(int(t["step"])==STEPS for t in ck["opt"]["state"].values())
    m=network().double();m.load_state_dict(ck["net"])
    return m.eval(),ck["mu"].numpy(),ck["sd"].numpy()


def calibrate(net,cal):
    x,a,y,_,_=cal
    best,val=predict(net,x,a);j=np.arange(len(a))
    d=y[j,best,2]-y[j,a,2]
    rows=[]
    for q in GRID:
        cut=min(0.,float(np.quantile(val,q))) if q else -1.e6
        on=val<cut
        risk=d+.30*np.maximum(d-1.,0.)
        rows.append(dict(q=q,cut=cut,changes=int(on.sum()),gap=float((on*d).mean()),
                         harm1=int(((d>1.)&on).sum()),risk=float((on*risk).mean())))
    choice=min(rows,key=lambda t:t["risk"])
    return dict(grid=rows,**choice)


def train(job):
    u,v,s,col=job;configure(s)
    x,a,y,_,_=dataset(v,u,OLD[:2])
    xx=vector(x,a);mu=xx.mean((0,1));sd=xx.std((0,1)).clip(.03)
    z=torch.tensor(((xx-mu)/sd).clip(-6.,6.),dtype=torch.float32)
    diff=y[:,:,col]-y[np.arange(len(a)),a,None,col]
    delta=torch.tensor(diff,dtype=torch.float32)
    scale=1. if col==2 else 4.
    target=torch.asinh(delta/scale)
    valid=torch.tensor(np.arange(7)[None]!=a[:,None])
    # Same training rows and optimizer across all label horizons.
    model=network()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.012)
    rng=torch.Generator().manual_seed(s+32000)
    curve=[];bucket=[]
    for j in range(1,STEPS+1):
        idx=torch.randint(len(a),(128,),generator=rng)
        out=model(z[idx]);g=target[idx]
        weight=valid[idx]/(1.+.13*g.abs())
        val=F.smooth_l1_loss(out[...,0],g,beta=.45,reduction="none")
        bad=F.smooth_l1_loss(F.softplus(out[...,1]),g.relu(),beta=.45,reduction="none")
        prob=F.binary_cross_entropy_with_logits(out[...,2],(delta[idx]>1).float(),reduction="none")
        loss=((val+.40*bad+.20*prob)*weight).sum()/weight.sum()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();bucket.append(loss.item())
        if j%128==0:curve.append([j,float(np.mean(bucket))]);bucket=[]
    name=NAMES[col];f=v/"private"/f"value_{name}_{s}.pt"
    assert not f.exists()
    torch.save(dict(name=name,seed=s,step=STEPS,net=model.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd),
              opt=opt.state_dict(),curve=curve),f)
    rec=dict(name=name,seed=s,curve=curve,sha=digest(f),steps=STEPS)
    net=load(v,rec);packed(net)
    rec["cal"]=calibrate(net,dataset(v,u,["cal"]))
    print("PASS",s,name,rec["cal"]["changes"],rec["cal"]["gap"],flush=True)
    return rec


def main(u,v,jobs):
    configure(5101)
    with ProcessPoolExecutor(jobs) as ex:models=list(ex.map(train,[(u,v,s,j) for s in SEEDS for j in range(3)]))
    x,a,y,parent,_=dataset(v,u,["diagnosis"])
    data=[]
    for r in models:
        pick,val=predict(load(v,r),x,a)
        data.append(np.where(val<r["cal"]["cut"],pick,a))
    f=v/"export/p32_fork.npz";assert not f.exists()
    np.savez_compressed(f,base=a.astype("u1"),labels=y.astype("f"),parents=parent,period=x[:,0,28].astype("u1"),
      step=x[:,0,15].astype("u1"),picks=np.stack(data).reshape(3,3,len(a)).astype("u1"))
    summary=dict(models=models,seeds=list(SEEDS),names=NAMES,code=CODE,hardware=False,
         sources=dataset(v,u,OLD)[-1],policy=digest(u/"private/policy.json"),sha=digest(f),
         train=[30122105,30122106],cal=30122107,diagnosis=30122108)
    store_json(f.with_suffix(".json"),summary)
    print("PASS 9 value heads and diagnosis")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("u",type=Path);p.add_argument("v",type=Path);p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args();main(a.u,a.v,a.jobs)
