"""Post-hoc projection diagnostic. Fix the P27 vote before replacing physical paths."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import torch
import p26_core as core
from p19_bench import digest,store_json
from p26_train import configure
from p26_model import slice_data,batch,plain_integrate,altered,tensor
from p26_predict import fitted
from p27_model import history
from p27_eval import load,mean,VIEWS,SEEDS,simulate

ROOTS={"new":27122101,"follow":27122103}
NAMES=["vote"]+[k+"_"+g for k in ("joint","locked") for g in ("full","half","gate","roll")]
RES=Path(__file__).resolve().parents[1]/"results"


def contrast(y):
    return 1000.*(y[:,1:]-y[:,:1])


@torch.inference_mode()
def predict(r,d,a,models,teacher):
    z=simulate(d,a,1)
    h=history(dict(a,hist=z["hist"]))
    t=teacher(h)[0]
    act=tensor(z["action"])
    base=z["pilot"]
    w,_,g=models["vote"](h,act)
    w=w.double().numpy()
    w/=w.sum(1,keepdims=True)
    g=g.double().numpy()
    prior=h["prior"].double().numpy()
    prior/=prior.sum(1,keepdims=True)
    start=mean(prior,base)[...,0]
    q=start+g*(mean(w,base)[...,0]-start)
    out=[q];deltas=[]
    for k in ("joint","locked"):
        _,p,c=models[k](h,act,t if k=="locked" else None)
        paths=plain_integrate(r,a,altered(a["extra"],p.numpy()))
        # Compare a change in the last four worlds at one common posterior.
        v=g*mean(w[:,4:],paths-base[:,4:])[...,0]
        c=c.double().numpy()
        out.extend([q+v,q+.5*v,q+c*v,q+np.roll(c,1,axis=1)*v])
        deltas.append(contrast(v))
    out=np.stack(out)
    picks=((out-a["ref"][None,:,None])**2).mean(-1).argmin(-1)
    return out,picks,deltas


def evaluate(est,lab):
    q,picks,dirs=est
    e=q-lab["y"][None,...,0]
    dq=np.sqrt(((1000.*(e[:,:,1:]-e[:,:,:1]))**2).mean((2,3)))
    absolute=1000.*np.sqrt((e**2).mean((2,3)))
    regret=lab["score"][np.arange(len(lab["y"]))[None],picks]-lab["score"].min(1)[None]
    x=contrast(e[0])
    proj=[]
    for idx,d in enumerate(dirs):
        # Retrospective upper bounds for multiplying one residual by a scalar.
        # The six *contrast* coordinates share one anchor. Independent coefficients
        # can violate that constraint and cannot be used as predictions.
        b=(x*d).mean(-1);l=(d*d).mean(-1)
        u=np.clip(-b.mean(1)/np.maximum(l.mean(1),1.e-25),0.,1.)
        v=np.clip(-b/np.maximum(l,1.e-25),0.,1.)
        best=np.sqrt(((x+u[:,None,None]*d)**2).mean((1,2)))
        split=np.sqrt(((x+v[:,:,None]*d)**2).mean((1,2)))
        assert np.all(split<=best+1.e-8)
        assert np.all(best<=dq[[0,1+idx*4,2+idx*4]].min(0)+1.e-8)
        proj.append(np.column_stack([u,u==0,u==1,np.sqrt(l.mean(1)),best,split]))
    return np.stack([dq,absolute,regret],-1),picks,np.stack(proj)


def one(args):
    x,d,panel,s=args
    group,view=panel.split("_")
    r=d/group/view
    core.ROOTS["fresh"]=ROOTS[group]
    configure(s)
    teacher=fitted(x,"longvote",s)
    nets={k:load(x,d,s,k)[0] for k in ("vote","joint","locked")}
    allrows=[]
    for j in range(0,256,32):
        a=batch(r,"fresh",j)
        pred=[predict(r,d,slice_data(a,slice(i,i+16)),nets,teacher) for i in range(0,256,16)]
        y=core.labels(r,"fresh",j)
        allrows.extend(evaluate(item,slice_data(y,slice(i*16,i*16+16))) for i,item in enumerate(pred))
        print(panel,s,j,flush=True)
    return [np.concatenate(v,1) for v in zip(*allrows)]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    panels=[k+"_"+v for k in ROOTS for v in VIEWS]
    with ProcessPoolExecutor(a.jobs) as pool:
        parts=list(pool.map(one,[(a.x,a.d,k,s) for k in panels for s in SEEDS]))
    result={}
    for key,values in zip(("metrics","picks","projections"),zip(*parts)):
        v=np.stack(values)
        result[key]=v.reshape(4,3,*v.shape[1:]).astype("u1" if key=="picks" else "f")
    file=a.out/"p27_direction.npz"
    np.savez_compressed(file,**result)
    store_json(file.with_suffix(".json"),dict(sha=digest(file),code=digest(Path(__file__)),names=NAMES,
        roots=ROOTS,panels=panels,seeds=list(SEEDS),metrics=["dq","angle","regret"],hardware=False,
        oracle=["scale","zero","full","delta_rms","best_scalar","best_contrasts"],
        sources={k:digest(RES/f"p27_{k}.json") for k in ("results","follow")}))
    print("PASS fixed-posterior directions")
