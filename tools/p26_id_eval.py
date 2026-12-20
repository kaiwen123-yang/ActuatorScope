"""Evaluate frozen recognition, weighting and physically replayed drive alternatives."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import torch
from torch.nn.functional import one_hot

from p19_bench import digest,store_json
import p26_core as core
from p26_model import batch,observed,plain_integrate,altered,AXES,SEEDS
from p26_id_data import ROOT
from p26_id_fit import LEVELS,Identifier,NAMES,features,key,flat,STEPS
from p26_train import configure
from p26_eval import decide,metric,FIELDS
from p26_paired import architecture

POST=("grid","longvote","longjoint","separate","joint")
METHODS=("grid","physical8","longvote","longjoint","separate_weight","joint_weight",
         "separate_replay","joint_replay","separate_checked","joint_checked")
ID_FIELDS=("delay_error_ms","filter_abs","speed_log","accel_log","wrong_delay","wrong_filter",
           "wrong_speed","wrong_accel","wrong_tuple","class_nll","top4_miss","speed_limit_error","accel_limit_error")


def load(root,seed):
    models={};receipts=[]
    for k in (*NAMES,"longvote","longjoint"):
        folder=root/"private"/("id" if k in NAMES else "fits")/f"{k}_{seed}"
        file=folder/"final.pt";info=json.loads((folder/"done.json").read_text())
        assert info["sha"]==digest(file) and info["cfg"]["steps"]==STEPS
        assert info["cfg"]["train"]==19122001 and info["cfg"]["seed"]==seed
        model=Identifier(k) if k in NAMES else architecture(k)
        model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        models[k]=model.eval()
        receipts.append(dict(model=k,seed=seed,sha=info["sha"],trace=info.get("trace",[])))
    return models,receipts


def mass(w,p):
    ids=flat(key(torch.tensor(p[:,:,AXES],dtype=torch.float64)))
    return (one_hot(ids,108).double().numpy()*w[:,:,None]).sum(1)


def rebalance(w,p,posterior):
    ids=flat(key(torch.tensor(p[:,:,AXES],dtype=torch.float64))).numpy()
    # Protect against tiny predicted probabilities. Score every tuple as one object.
    s=np.log(np.take_along_axis(posterior,ids,1).clip(1e-8))
    adjusted=w*np.exp(np.clip(.4*(s-(s*w).sum(1,keepdims=True)),-2.,2.))
    return adjusted/adjusted.sum(1,keepdims=True)


def proposal(a,posterior):
    # Use the most likely complete triple at each delay, preserving the nuisance parameters
    # from the previously profiled explanation of that same delay.
    p=a["extra"].copy()
    pr=posterior.reshape(-1,4,27)
    k=pr.argmax(2)
    for j,col in enumerate(AXES[1:]):
        p[:,:,col]=np.array(LEVELS[j+1])[(k//(3**(2-j)))%3]
    return p,pr.sum(2)


def consistency(root,a,p):
    _,h=core.reconstruct(core.pc.native(root),a["rx"],p)
    rx=a["rx"]
    src=np.maximum(0,np.arange(240)-np.rint(1e3*rx[:,:,3]).astype(int))
    known=rx[:,:,4]==0
    trace=h[np.arange(len(rx))[:,None,None],np.arange(4)[None,:,None],src[:,None,:]]
    diff=(trace-rx[:,:,[1,5]][:,None])/np.array([.0006,.08])
    e=((np.sqrt(1+diff**2/9)-1)*known[:,None,:,None]).sum((2,3))
    return e/(2*known.sum(1)[:,None])


@torch.inference_mode()
def forward(root,a,models,check=False):
    x,c=features(a)
    h=observed(a)
    base=plain_integrate(root,a,a["p"])
    extra=plain_integrate(root,a,a["extra"])
    tr=np.concatenate([base,extra],1)
    w=a["w"]
    prior=h["prior"].double().numpy()
    p=np.concatenate([a["p"],a["extra"]],1)
    ref=a["ref"]
    old=np.column_stack([w,np.zeros_like(w)])
    y=dict(grid=decide(tr,old,p,ref),physical8=decide(tr,prior,p,ref))
    prob={"grid":mass(old,p)}
    weights={}
    for k in ["longvote","longjoint"]:
        wx,z=models[k](h)
        weights[k]=wx.double().numpy()
        yy,pp=tr,p
        if k=="longjoint":
            new=altered(a["extra"],z.numpy())
            pp=np.concatenate([a["p"],new],1)
            yy=np.concatenate([base,plain_integrate(root,a,new)],1)
        y[k]=decide(yy,weights[k],pp,ref)
        prob[k]=mass(weights[k],pp)
    for k in NAMES:
        prob[k]=models[k](x,c)[0].double().exp().numpy()
        prob[k]/=prob[k].sum(1,keepdims=True)
        wnew=rebalance(weights["longvote"],p,prob[k])
        y[k+"_weight"]=decide(tr,wnew,p,ref)
        alt,delay_prob=proposal(a,prob[k])
        trajectories=np.concatenate([base,plain_integrate(root,a,alt)],1)
        physical=np.concatenate([a["p"],alt],1)
        observed_err=consistency(root,a,alt)
        gate=np.minimum(1.,((1.+a["errors"][:,4:,0])/(1.+observed_err))**2)
        for mode,delta in [("replay",.2*delay_prob),("checked",.2*delay_prob*gate)]:
            mix=np.concatenate([w*(1.-delta.sum(1,keepdims=True)),delta],1)
            y[k+"_"+mode]=decide(trajectories,mix,physical,ref)
    if check:
        poison={**a,"ref":np.zeros_like(ref),"gain":np.zeros_like(a["gain"]),"plan":np.zeros_like(a["plan"])}
        xx,cc=features(poison)
        torch.testing.assert_close(x,xx,atol=0,rtol=0);torch.testing.assert_close(c,cc,atol=0,rtol=0)
        np.testing.assert_allclose(consistency(root,a,a["extra"]),a["errors"][:,4:,0],atol=1.e-9)
    return y,prob


def id_metrics(prob,theta):
    # Probability and moment evaluation in the *same quantized code book* for all methods.
    assert np.allclose(prob.sum(1),1.)
    code=key(torch.tensor(theta,dtype=torch.float64))
    truth=code.numpy()
    label=flat(code).numpy()
    z=prob.reshape(-1,4,3,3,3)
    marg=[z.sum(tuple(j for j in range(1,5) if j!=k)) for k in range(1,5)]
    est=np.column_stack([p@np.array(v) if j<2 else p@np.log(v)
                        for j,(p,v) in enumerate(zip(marg,LEVELS))])
    actual=theta.astype(float).copy()
    actual[:,2:]=np.log(actual[:,2:])
    wrong=np.column_stack([p.argmax(1)!=truth[:,i] for i,p in enumerate(marg)])
    assignment=prob.argmax(1)
    top=np.argsort(-prob,axis=1,kind="stable")[:,:4]
    high=np.column_stack([marg[i][:,-1]>.5 for i in [2,3]])
    truth_high=truth[:,2:]==2
    return np.column_stack([abs(est-actual),wrong,assignment!=label,
                -np.log(prob[np.arange(len(label)),label].clip(1.e-8)),~(top==label[:,None]).any(1),high!=truth_high])


def one(task):
    root,seed,out=task
    configure(seed);core.ROOTS["fresh"]=ROOT
    models,receipts=load(root,seed)
    r=root/"idset"
    metrics=[];inferred=[];hashes=[]
    for j in range(0,256,32):
        data=batch(r,"fresh",j)
        predictions=[];post=[]
        for b in range(0,256,32):
            y,prob=forward(r,{k:v[b:b+32] for k,v in data.items()},models,b==j==0)
            predictions.append(y);post.append(prob)
        truth=core.labels(r,"fresh",j)
        hashes.append(digest(r/"bank"/f"fresh_{j:04}.json"))
        metrics.append(np.stack([metric([np.concatenate([e[k][i] for e in predictions]) for i in range(5)],truth)[0]
                                 for k in METHODS]))
        inferred.append(np.stack([id_metrics(np.concatenate([e[k] for e in post]),truth["theta"][:,2:])
                                  for k in POST]))
        print("PASS",seed,j,flush=True)
    file=out/f"predict_{seed}.npz"
    np.savez_compressed(file,x=np.concatenate(metrics,axis=1).astype("f"),
                        ids=np.concatenate(inferred,axis=1).astype("f"))
    store_json(file.with_suffix(".json"),dict(models=receipts,inputs=hashes,sha=digest(file)))
    return seed


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(3) as pool:
        assert list(pool.map(one,[(a.root,s,a.out) for s in SEEDS]))==list(SEEDS)
    features=[];models=[];inputs=[]
    for seed in SEEDS:
        f=a.out/f"predict_{seed}.npz"
        v=json.loads(f.with_suffix(".json").read_text())
        assert v["sha"]==digest(f)
        assert not inputs or inputs==v["inputs"]
        inputs=v["inputs"];models.extend(v["models"])
        features.append(np.load(f,allow_pickle=False))
    out=a.out/"p26_id.npz"
    np.savez_compressed(out,**{k:np.stack([v[k] for v in features])for k in ("x","ids")})
    code={k:digest(Path(__file__).with_name(k)) for k in ["p26_id_eval.py","p26_id_fit.py","p26_id_data.py"]}
    store_json(out.with_suffix(".json"),dict(sha=digest(out),code=code,seed=ROOT,inputs=inputs,
             models=models,post=list(POST),methods=list(METHODS),fields=list(FIELDS),estimates=list(ID_FIELDS),
             hardware=False))
    print("PASS 3 seeds, 256 whole parents")
