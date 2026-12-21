"""Learn a first-proposal veto with whole-episode outcomes, calibrated only on 30122107."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from p33_propose import data,pair,OLD,SEEDS,read,inputs,e,store_json,sha,RES,CODE as BASE
from p33_inputs import SPEC,PLAN,ID

GRID=[0.,.10,.25,.50,.75,.90,1.]
STEPS=768
CODE={**BASE,"p33_inputs.py":ID,Path(__file__).name:sha(Path(__file__))}


def model():
    return nn.Sequential(nn.Linear(68,32),nn.Tanh(),nn.Linear(32,3))


def fit(job):
    z,u,sid=job;s=SEEDS[sid];e.configure(s)
    train=[data(z,u,k)[0] for k in OLD[:2]]
    x=np.concatenate([v["x"][sid,v["on"][sid]] for v in train]).astype(float)
    y=np.concatenate([(v["metrics"][sid,1,:,0]-v["metrics"][sid,0,:,0])[v["on"][sid]] for v in train])
    mu=x.mean(0);sd=x.std(0).clip(.025)
    xx=torch.tensor(((x-mu)/sd).clip(-6,6),dtype=torch.float32)
    yy=torch.tensor(y);net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02)
    rng=torch.Generator().manual_seed(330000+s)
    curve=[];chunk=[]
    for j in range(1,STEPS+1):
        ix=torch.randint(len(y),(96,),generator=rng)
        out=net(xx[ix]);d=yy[ix]
        loc=F.smooth_l1_loss(out[:,0],d.asinh(),beta=.4)
        tail=F.smooth_l1_loss(F.softplus(out[:,1]),torch.log1p(d.relu()),beta=.2)
        bad=F.binary_cross_entropy_with_logits(out[:,2],(d>1.).float(),pos_weight=torch.tensor(3.))
        loss=loc+.7*tail+.25*bad
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();chunk.append(loss.item())
        if not j%96:curve.append([j,float(np.mean(chunk))]);chunk=[]
    f=z/"private"/f"risk_{s}.pt";assert not f.exists()
    torch.save(dict(seed=s,step=STEPS,model=net.state_dict(),opt=opt.state_dict(),
                    mu=torch.tensor(mu),sd=torch.tensor(sd),curve=curve),f)
    return dict(sha=sha(f),seed=s,curve=curve,steps=STEPS,n=len(y),harm1=int((y>1.).sum()))


def load(z,r):
    f=z/"private"/f"risk_{r['seed']}.pt"
    assert sha(f)==r["sha"]
    ck=torch.load(f,map_location="cpu",weights_only=True)
    assert ck["seed"]==r["seed"] and ck["step"]==STEPS and ck["curve"]==r["curve"]
    assert all(int(entry["step"])==STEPS for entry in ck["opt"]["state"].values())
    net=model().double();net.load_state_dict(ck["model"])
    return net.eval(),ck["mu"].numpy(),ck["sd"].numpy()


@torch.inference_mode()
def predict(net,x):
    model,mu,sd=net
    out=model(torch.from_numpy(((x.astype(float)-mu)/sd).clip(-6.,6.)))
    return (out[:,0]+.65*F.softplus(out[:,1])+.35*out[:,2].sigmoid()).numpy()


def scores(z,models,d):
    return np.stack([predict(load(z,r),d["x"][i]) for i,r in enumerate(models)])


def calibrate(d,s):
    values=d["metrics"][...,0].astype(float);on=d["on"]
    b=values[:,0];f=values[:,1]
    parent=lambda x:x.mean(0).reshape(256,8).mean(1)
    cvar=lambda x:float(np.sort(x)[-13:].mean())
    rows=[]
    for q in GRID:
        cuts=np.array([-1.e6 if q==0 else 1.e6 if q==1 else np.quantile(row[ok],q)
                        for row,ok in zip(s,on)])
        keep=on&(s<cuts[:,None]);total=parent(np.where(keep,f,b))
        delta=total-parent(b)
        tail=cvar(total)-cvar(parent(b))
        cost=float(delta.mean()+.25*tail+.30*np.maximum(delta-1.,0.).mean())
        rows.append(dict(q=q,cuts=cuts.tolist(),kept=int(keep.sum()),events=int(on.sum()),
               gap=float(delta.mean()),tail=tail,harm=int((delta>1).sum()),objective=cost))
    return rows,min(range(len(rows)),key=lambda j:rows[j]["objective"])


def test(job):
    z,u,v,key,j,src=job
    e.configure(5101)
    a=read(z,key,j)
    rows=[pair(z,u,v,s,inputs(a,s),src,j==0) for s in range(3)]
    print("PASS",key,j,flush=True)
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def main(b,u,v,z,jobs):
    with ProcessPoolExecutor(3) as pool:models=list(pool.map(fit,[(z,u,i) for i in range(3)]))
    old={k:data(z,u,k) for k in OLD}
    cal=old["cal"][0]
    grid,choice=calibrate(cal,scores(z,models,cal))
    rec=dict(models=models,grid=grid,choice=choice,inputs=sum([val[1] for val in old.values()],[]),
             code=CODE,plan=sha(PLAN),pre=sha(RES/"p32_fork.json"),train=[30122105,30122106],cal=30122107,diag=30122108)
    path=z/"private/gate.json";assert not path.exists()
    store_json(path,rec);locked=sha(path)
    print("LOCKED",grid[choice],flush=True)
    clock=e.clocks(b,20)
    work=[(z,u,v,k,j,clock[(8*j+np.arange(256))%72]) for k in SPEC for j in range(0,256,32)]
    with ProcessPoolExecutor(jobs) as ex:blocks=list(ex.map(test,work))
    groups=[cal,old["diagnosis"][0]]
    for i in (0,8,16):
        groups.append({k:np.concatenate([row[k] for row in blocks[i:i+8]],axis=2 if k in ("metrics","actions") else 1)
                 for k in blocks[0]})
    output={k:np.stack([g[k] for g in groups]) for k in ("on","tick","metrics","actions")}
    output["scores"]=np.stack([scores(z,models,g) for g in groups])
    assert sha(path)==locked and json.loads(path.read_text())==rec
    f=z/"export/p33_gate.npz";assert not f.exists()
    np.savez_compressed(f,**output)
    store_json(f.with_suffix(".json"),dict(**rec,sha=sha(f),hardware=False,lock=sha(path),
              loads=["cal","diagnosis",*SPEC],sources=[sha(z/"cache"/f"{k}_{j:04d}.json")
                             for k in SPEC for j in range(0,256,32)]))
    print("PASS first-decision tail experiment")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("b","u","v","z"):cli.add_argument(k,type=Path)
    cli.add_argument("--jobs",type=int,default=6);a=cli.parse_args()
    main(a.b,a.u,a.v,a.z,a.jobs)
