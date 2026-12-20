"""Frozen crossed interventions on P26, kept outside the P27 new root."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import p26_core as core
from p19_bench import digest,store_json
from p26_predict import fitted
from p26_model import SEEDS,batch,plain_integrate,observed,altered,slice_data
from p26_train import configure

PANELS=("repeat/dense","repeat/coarse","idset")
ARMS=("vote","other_weights","other_path","joint","state","future","filter","speed","accel","half")
FIELDS=("dq","q","iq","shaft","regret")
DIAG=("step_size","oracle_error","zero_step","full_step","linear_size","linear_residual","linear_nonpositive","weight_move","candidate_gain","sampled_step","above10","above100","opposite","tangent_minus_step")
RES=Path(__file__).resolve().parents[1]/"results"


def effect(x):
    return (x[:,1:]-x[:,:1])*1000


def rms(x):
    return np.sqrt(np.mean(x*x,axis=(1,2)))


@torch.inference_mode()
def predict(root,a,vote,joint):
    inp=observed(a)
    w0,_=vote(inp);w,z=joint(inp)
    w0=w0.double().numpy();w=w.double().numpy()
    orig=a["extra"]
    new=altered(orig,z.numpy())
    first=plain_integrate(root,a,a["p"])
    extra=plain_integrate(root,a,orig)
    def mix(b,extra):
        return np.einsum("bm,bmktc->bktc",b,np.concatenate([first,extra],1),optimize=True)
    def path(p,hist=None):
        return plain_integrate(root,a,p,hist=hist)
    second=path(new)
    means=[mix(w0,extra),mix(w,extra),mix(w0,second),mix(w,second),mix(w,path(orig,new)),mix(w,path(new,orig))]
    for col in (10,11,12):
        par=orig.copy()
        par[:,:,col]=new[:,:,col]
        means.append(mix(w,path(par)))
    base=np.concatenate([orig[:,:,10:11],np.log(orig[:,:,11:13])],2)
    delta=z.numpy()-base
    means.append(mix(w,path(altered(orig,base+.5*delta))))
    # True analytic local change at the original path, 5 ms evaluation grid only.
    v,d,_,_=core.branch(root,a["rx"][:,:,0],orig,a["plan"],a["gain"],step=5)
    np.testing.assert_allclose(v,extra[:,:,:,::5],atol=1.e-6,rtol=2.e-5)
    lin=np.einsum("bm,bmktj,bmj->bkt",w[:,4:],d[...,0,:],delta,optimize=True)
    old=means[1][...,0]
    step=effect(means[3][...,0]-old)
    tangent=effect(lin)
    pick=[np.argmin(np.mean((y[...,0]-a["ref"][:,None])**2,axis=2),axis=1) for y in means]
    return means,pick,step,tangent,np.abs(w-w0).sum(1)*.5


def score(item,target):
    means,picks,step,linear,tv=item
    actual=target["score"]
    costs=[]
    for y,pick in zip(means,picks):
        err=y-target["y"]
        q,i,t=rms(err).T
        costs.append(np.column_stack([rms(effect(err[...,0])),1000*q,i,t,
                     actual[np.arange(len(pick)),pick]-actual.min(1)]))
    e=effect(means[1][...,0]-target["y"][...,0])
    norm=(step*step).mean((1,2))
    alpha=np.clip(-(step*e).mean((1,2))/np.maximum(norm,1.e-18),0,1)
    oracle=rms(e+alpha[:,None,None]*step)
    assert np.all(oracle<=np.minimum(costs[1][:,0],costs[3][:,0])+1.e-7)
    short=step[:,:,::5]
    diagnostics=np.column_stack([rms(step),oracle,alpha==0.,alpha==1.,rms(linear),
                        rms(short-linear),(short*linear).mean((1,2))<=0,tv,
                        costs[1][:,0]-costs[3][:,0],rms(short),
                        rms(linear)>10*np.maximum(rms(short),1.e-4),
                        rms(linear)>100*np.maximum(rms(short),1.e-4),
                        (short*linear).mean((1,2))<0,rms(linear)-rms(short)])
    assert np.isfinite(diagnostics).all()
    return np.stack(costs),diagnostics


def one(task):
    root,folder,seed,panel=task
    configure(seed)
    v=fitted(root,"longvote",seed)
    j=fitted(root,"longjoint",seed)
    path=root/PANELS[panel]
    core.ROOTS["fresh"]=26122002 if panel<2 else 26122003
    rows=[];diag=[]
    for i in range(0,256,32):
        a=batch(path,"fresh",i)
        results=[predict(path,slice_data(a,slice(b,b+32)),v,j) for b in range(0,256,32)]
        y=core.labels(path,"fresh",i)
        for pos,result in enumerate(results):
            c,d=score(result,slice_data(y,slice(32*pos,32*pos+32)))
            rows.append(c);diag.append(d)
        print("done",panel,seed,i,flush=True)
    costs=np.concatenate(rows,axis=1)
    s=SEEDS.index(seed)
    if panel<2:
        prior=np.load(RES/"p26_repeat.npz",allow_pickle=False)["metrics"][s,panel,5:7,:,:5]
    else:
        prior=np.load(RES/"p26_id.npz",allow_pickle=False)["x"][s,2:4,:,:5]
    np.testing.assert_allclose(costs[[0,3]],prior,rtol=3.e-5,atol=2.e-5)
    dest=folder/f"cross_{panel}_{s}.npz"
    np.savez_compressed(dest,values=costs,diag=np.concatenate(diag))
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(a.jobs) as pool:
        paths=list(pool.map(one,[(a.root,a.out,s,i) for i in range(3) for s in SEEDS]))
    avg=[];davg=[];seedmean=[]
    for i in range(3):
        r=[np.load(f,allow_pickle=False) for f in paths[3*i:3*i+3]]
        x=np.stack([j["values"] for j in r])
        avg.append(x.mean(0))
        davg.append(np.stack([j["diag"] for j in r]).mean(0))
        seedmean.append(x.mean(2))
    dest=a.out/"p27_cross.npz"
    np.savez_compressed(dest,history=np.stack(avg),diag=np.stack(davg),seeds=np.stack(seedmean))
    store_json(dest.with_suffix(".json"),dict(sha=digest(dest),code=digest(Path(__file__)),arms=list(ARMS),
               fields=list(FIELDS),diagnostics=list(DIAG),panels=list(PANELS),old=True))
    print("PASS recovered 18 prior method/view/seed outputs")
