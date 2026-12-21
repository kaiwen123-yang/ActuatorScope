"""Post-primary follow-up. Ridge fit on all 21 cost differences with whole-root calibration."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
import torch
import p26_core as core
from p19_bench import digest,store_json
from p26_model import batch,slice_data,SEEDS
from p26_train import configure
from p30_features import models,run_bank,proposals,data,CODE as PREVIOUS
from p30_pair_input import ROOTS

TRAIN=["main_dense","fresh1_dense","fresh2_dense","fresh3_dense"]
CAL=["rep_dense","fresh4_dense"]
MODES=["all","no_sens","vote_only"]
NAMES=["base","selected","full","half","no_sens","vote_only","joint"]
CODE={**PREVIOUS,Path(__file__).name:digest(Path(__file__))}
ALPHA=[0.,.125,.25,.5,.75,1.]


def design(x,mode):
    v=x.copy()
    if mode=="no_sens":v[:,:,44:]=0.
    if mode=="vote_only":v[:,:,22:44]=0.
    z=np.arcsinh(v)
    cross=np.arcsinh(v[:,:,22:44]-v[:,:,:22])
    if mode=="vote_only":cross[:]=0.
    return np.concatenate([z,cross],2)


def fit(x,y,k):
    # Centering avoids learning one arbitrary action offset. A common scalar
    # score per candidate keeps all 21 predicted pairwise differences transitive.
    z=design(x,k)
    z-=z.mean(1,keepdims=True)
    sd=z.std((0,1)).clip(.02)
    u=(z/sd).clip(-6.,6.)
    l,r=np.triu_indices(7,1)
    raw=x[:,:,0]
    gap=raw[:,l]-raw[:,r]
    target=(y[:,l]-y[:,r]-gap).clip(-30.,30.)
    weights=1./(1.+np.abs(gap)/3.)
    dim=u.shape[2]
    gram=np.zeros((dim,dim));rhs=np.zeros(dim)
    for i in range(len(l)):
        a=u[:,l[i]]-u[:,r[i]]
        w=weights[:,i]
        gram+=a.T@(a*w[:,None]);rhs+=a.T@(target[:,i]*w)
    beta=np.linalg.solve(gram+np.eye(dim)*.02*weights.sum(),rhs)
    return np.stack([sd,beta])


def costs(x,k,pars):
    z=design(x,k)
    d=((z-z.mean(1,keepdims=True))/pars[0]).clip(-6.,6.)@pars[1]
    return x[:,:,0],d


def train(t):
    old={k:data(t,k) for k in TRAIN+CAL}
    params=[];tables=[];alpha=[]
    for j in range(3):
        x=np.concatenate([old[k]["feat"][j] for k in TRAIN])
        y=np.concatenate([old[k]["actual"] for k in TRAIN])
        pp=[];ss=[];aa=[]
        for mode in MODES:
            p=fit(x,y,mode)
            q=[]
            for tag in CAL:
                v=old[tag]
                c,d=costs(v["feat"][j],mode,p)
                r=np.array([v["actual"][np.arange(len(c)),(c+a*d).argmin(1)].mean() for a in ALPHA])
                q.append(r-r[0])
            q=np.stack(q)
            valid=np.all(q<=0.,axis=0)
            selected=np.where(valid,q.mean(0),np.inf).argmin()
            pp.append(p);ss.append(q);aa.append(ALPHA[selected])
        params.append(np.stack(pp));tables.append(np.stack(ss));alpha.append(aa)
    path=t/"private/pair.npz"
    assert not path.exists()
    np.savez_compressed(path,params=np.stack(params),sweep=np.stack(tables),alpha=np.stack(alpha))
    print("PASS train and calibration",alpha,flush=True)


def decide(x,params,alpha):
    orig=[];all_picks=[];new=[]
    for j in range(3):
        p=[]
        for i,k in enumerate(MODES):
            c,d=costs(x[j],k,params[j,i])
            learned=c+alpha[j,i]*d
            if i==0:
                p.extend([c.argmin(1),learned.argmin(1),(c+d).argmin(1),(c+.5*d).argmin(1)])
                orig.append(c);new.append(learned)
            else:p.append(learned.argmin(1))
        p.append(x[j,:,:,22].argmin(1))
        all_picks.append(np.stack(p))
    return np.stack(all_picks),np.stack([np.mean(v,0).argmin(1) for v in (orig,new)])


def one(task):
    x,d,b,c,t,k,j=task
    configure(5101)
    root=t/"pair"/k/"dense"
    core.ROOTS["fresh"]=ROOTS[k]
    a=batch(root,"fresh",j);nets=models(c)
    z=np.load(t/"private/pair.npz",allow_pickle=False)
    pp=[];ee=[]
    for pos in range(0,256,16):
        inp=slice_data(a,slice(pos,pos+16))
        bank=proposals(x,b,inp["rx"],inp["p"],inp["extra"])
        out,_=run_bank(d,root,inp,bank,"impact",nets)
        p,e=decide(np.stack([v[0] for v in out]),z["params"],z["alpha"])
        pp.append(p);ee.append(e)
    print(k,j,flush=True)
    return np.concatenate(pp,-1),np.concatenate(ee,-1),core.labels(root,"fresh",j)["score"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t"):p.add_argument(k,type=Path)
    p.add_argument("--train",action="store_true");p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    if a.train:train(a.t);raise SystemExit(0)
    tasks=[(a.x,a.d,a.b,a.c,a.t,k,j) for k in ROOTS for j in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as workers:r=list(workers.map(one,tasks))
    picks,ensemble,actual=[np.stack([np.concatenate([v[k] for v in r[j:j+8]],axis=axis)
                                  for j in (0,8)]) for k,axis in enumerate((-1,-1,0))]
    path=a.t/"export/p30_pair.npz"
    assert not path.exists()
    z=np.load(a.t/"private/pair.npz",allow_pickle=False)
    np.savez_compressed(path,picks=picks.astype("u1"),ensemble=ensemble.astype("u1"),
                        actual=actual,sweep=z["sweep"],alpha=z["alpha"])
    store_json(path.with_suffix(".json"),dict(code=CODE,sha=digest(path),hardware=False,models=MODES,
         train=TRAIN,cal=CAL,names=NAMES,seeds=list(SEEDS),roots=ROOTS,alpha=ALPHA,
         protocol=digest(Path(__file__).parents[1]/"experiments/phase1/p30_pair_plan.md"),
         fitted=digest(a.t/"private/pair.npz")))
    print("PASS two fresh roots and paired methods")
