"""Joint models versus matched vote heads. All seven predictions are complete before scoring."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import torch
from p19_bench import digest,store_json
from p26_core import labels
from p26_train import configure
from p26_model import SEEDS,slice_data,tensor,plain_integrate
from p27_model import history
from p27_features import simulate
from p28_eval import norm
from p28_bank import propose
from p29_bank import PANELS,read,ROOTS
from p29_prices import forecast,metrics,validate
from p29_fit import infer,MODES,PHYS,load,CODE
from p29_path import update

NAMES=[*MODES,"weights_only","path_only"]
SIG={**CODE,**{k:digest(Path(__file__).with_name(k)) for k in ("p29_eval.py","p29_prices.py")}}
BANKS=["p28","fit","impact"]


def nets(c):
    models=[];rows=[]
    for s in SEEDS:
        z={}
        for k in MODES:
            z[k],r=load(c,k,s)
            rows.append(r)
        models.append(z)
    return models,rows


@torch.inference_mode()
def predict(d,b,root,a,u,models):
    pre={}
    for k in ("fit","impact"):
        inp=dict(a,extra=u[k+"_extra"],errors=u[k+"_errors"])
        z=simulate(d,inp,1)
        h=history(dict(inp,hist=z["hist"]))
        pre[k]=(inp,h,tensor(z["action"]),z["pilot"],norm(h["prior"]))
    out=[]
    for models0 in models:
        v={};heads={}
        for name,model in models0.items():
            inp,h,actions,base,prior=pre["fit" if name=="fit_vote" else "impact"]
            w,z,g=infer(model,h,actions)
            w=norm(w);g=g.double().numpy()
            paths=base
            if name in PHYS:
                params=update(inp,z.numpy())
                paths=np.concatenate([base[:,:4],plain_integrate(root,inp,params)],1)
            v[name]=forecast(a,w,g,base,prior,paths)
            if name in ("vote_value","control"):heads[name]=(w,g,paths)
        _,_,_,base,prior=pre["impact"]
        w1,g1,paths=heads["control"]
        w0,g0,_=heads["vote_value"]
        v["weights_only"]=forecast(a,w1,g1,base,prior,base)
        v["path_only"]=forecast(a,w0,g0,base,prior,paths)
        out.append([v[k] for k in NAMES])
    p28=propose(b,a["rx"],a["p"],a["extra"])["pair"][0]
    old=np.concatenate([pre["fit"][3][:,:4],plain_integrate(root,a,p28)],1)
    return out,[old,pre["fit"][3],pre["impact"][3]]


def score(result,truth):
    vals,worlds=result
    y=truth["y"]
    z=np.stack([np.stack([metrics(m[0],y) for m in items]) for items in vals])
    picks=np.stack([np.stack([m[1] for m in items]) for items in vals])
    coverage=[]
    for w in worlds:
        e=1000.*(w[...,0]-y[:,None,:,:,0])
        gap=e[:,:,1:]-e[:,:,:1]
        rms=np.sqrt((gap**2).mean((2,3)))
        separate=np.sqrt((gap**2).mean(3).min(1).mean(1))
        coverage.append(np.column_stack([rms.min(1),separate,rms.mean(1)]))
    return z,picks,np.stack(coverage)


def one(task):
    x,d,b,c,panel,lo=task
    configure(SEEDS[0])
    models,rec=nets(c)
    blocks=[];diags=[]
    for j in range(lo,lo+128,32):
        root,k,a,u=read(x,c,panel,j)
        validate(panel.split("_")[0],a)
        predicted=[]
        for t in range(0,256,16):
            ids=slice(t,t+16)
            predicted.append(predict(d,b,root,slice_data(a,ids),slice_data(u,ids),models))
        target=labels(root,k,j)
        blocks.extend(score(v,slice_data(target,slice(n*16,n*16+16))) for n,v in enumerate(predicted))
        diags.append(np.stack([u[k+"_diag"] for k in ("fit","impact")]))
        print(panel,j,flush=True)
    return [np.concatenate(t,ax) for t,ax in zip(zip(*blocks),(2,3,1))]+[np.concatenate(diags,1)],rec


def check(x,d,b,c):
    configure(5101)
    r,_,a,u=read(x,c,"train",0)
    models,_=nets(c)
    obs=slice_data(a,slice(0,8));bank=slice_data(u,slice(0,8))
    base,world=predict(d,b,r,obs,bank,models)
    obs["plan"][1:,3]+=.07;obs["plan"][:,:,105:]+=.1
    obs["ref"][:]=0.
    other,_=predict(d,b,r,obs,bank,models)
    for left,right in zip(base,other):
        for original,changed in zip(left,right):
            np.testing.assert_allclose(original[0][:,[0,1,2,4,5,6],:105],changed[0][:,[0,1,2,4,5,6],:105],atol=1.e-7)
    print("PASS history, suffix and cross-candidate isolation in 27 method/seed combinations")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=10);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.check:check(a.x,a.d,a.b,a.c);raise SystemExit(0)
    tasks=[(a.x,a.d,a.b,a.c,v,j) for v in PANELS for j in (0,128)]
    with ProcessPoolExecutor(a.jobs) as workers:parts=list(workers.map(one,tasks))
    assert all(t[1]==parts[0][1] for t in parts)
    out={}
    for idx,(name,axis) in enumerate((("metrics",2),("picks",3),("coverage",1),("diag",1))):
        v=np.stack([np.concatenate([parts[j][0][idx],parts[j+1][0][idx]],axis) for j in range(0,16,2)])
        if name=="metrics":
            out["individual"]=v[...,0].astype("f")
            out["seeds"]=v.mean(3)
            v=v.mean(1)
        out[name]=v.astype("u1" if name=="picks" else "f")
    f=a.c/"export/p29_joint.npz"
    assert not f.exists()
    np.savez_compressed(f,**out)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=SIG,names=NAMES,banks=BANKS,seeds=list(SEEDS),
              panels=PANELS,roots=ROOTS,training=19122001,hardware=False,models=parts[0][1],
              source=digest(a.c/"export/p29_prices.json"),
              banks_sha=[digest(a.c/"cache"/f"{v}_{j:04d}.json") for v in PANELS for j in range(0,256,32)]))
    print("PASS",out["metrics"].shape,"complete")
