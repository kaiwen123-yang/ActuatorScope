"""Evaluate frozen P26 branches without exposing future responses to any predictor."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from p19_bench import digest,store_json
from p26_model import (SEEDS,MODES,AXES,World,observed,batch,plain_integrate,altered,labels,
                       slice_data)
from p26_train import order,configure
from p26_core import branch

KINDS=(*MODES,"bounded")
NAMES=("grid","equal8","physical8","profiles",*KINDS,"weight_only","state_only","future_only",
       "bounded_weight","bounded_state","bounded_future")
FIELDS=("dq_mrad","q_mrad","iq_A","torque_Nm","regret_mrad","delay_abs_ms","filter_abs",
        "speed_log","accel_log","delay_wrong","limit_speed","limit_accel","extra_mass","anchor_gain_mrad")
OUT=Path(__file__).resolve().parents[1]/"results"


def networks(root,seed):
    import hashlib
    rec=json.loads((OUT/"p26_training.json").read_text())
    nets={}
    for m in KINDS:
        d=root/"private"/"fits"/f"{m}_{seed}"
        v=json.loads((d/"done.json").read_text())
        f=d/"final.pt"
        listed=next(r for r in rec["models"] if r["seed"]==seed and r["mode"]==m)
        assert digest(f)==v["sha"]==listed["sha"] and v["history"][-1][0]==256
        assert v["cfg"]["order"]==hashlib.sha256(order(seed).tobytes()).hexdigest()
        assert v["cfg"]["train"]==19122001
        net=World("guided" if m=="bounded" else m)
        net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
        nets[m]=net.eval()
    return nets


def decide(y,w,p,ref):
    np.testing.assert_allclose(w.sum(1),1.,atol=3.e-7)
    pred=(w[:,:,None,None,None]*y).sum(1)
    cost=np.sqrt(np.mean((pred[...,0]-ref[:,None])**2,axis=-1))
    pick=cost.argmin(1)
    # A weighted parameter summary is not the state used for integration.
    axes=p[:,:,AXES].copy()
    axes[:,:,2:]=np.log(axes[:,:,2:])
    est=(w[:,:,None]*axes).sum(1)
    prob=np.stack([(w*(p[:,:,7]==d)).sum(1) for d in range(1,5)],axis=1)
    mode=1+prob.argmax(1)
    return pred,pick,est,mode,w[:,4:].sum(1)


@torch.inference_mode()
def predict(root,a,nets,verify=False):
    h=observed(a)
    n=len(a["rx"])
    y0=plain_integrate(root,a,a["p"])
    p0=a["extra"]
    q0=plain_integrate(root,a,p0)
    base=np.concatenate([y0,q0],1)
    pars=np.concatenate([a["p"],p0],1)
    prior=h["prior"].numpy().astype(float)
    w0=a["w"]
    weights={"grid":np.column_stack([w0,np.zeros_like(w0)]),
             "equal8":np.full_like(prior,.125),"physical8":prior,
             "profiles":np.column_stack([np.zeros_like(w0),prior[:,4:]*5.])}
    out={k:decide(base,v,pars,a["ref"]) for k,v in weights.items()}
    def prop(p):
        return np.concatenate([a["p"],p],1)
    for name,net in nets.items():
        w,z=net(h)
        w=w.numpy().astype(float)
        new=altered(p0,z.numpy())
        pred=plain_integrate(root,a,new)
        out[name]=decide(np.concatenate([y0,pred],1),w,prop(new),a["ref"])
        if name in ("guided","bounded"):
            prefix="" if name=="guided" else "bounded_"
            for k,cur,ini in (("weight_only",p0,p0),("state_only",p0,new),("future_only",new,p0)):
                tr=q0 if k=="weight_only" else plain_integrate(root,a,cur,hist=ini)
                key=prefix+k.removesuffix("_only") if prefix else k
                out[key]=decide(np.concatenate([y0,tr],1),w,prop(cur),a["ref"])
        if verify and name=="guided":
            sl=slice(0,4)
            z0=branch(root,a["rx"][sl,:,0],new[sl],a["plan"][sl],a["gain"][sl])[0]
            np.testing.assert_allclose(pred[sl],z0,rtol=2e-5,atol=1.e-6)
    assert set(out)==set(NAMES)
    return out


def metric(item,truth):
    pred,pick,est,mode,mass=item
    err=pred-truth["y"]
    q,i,t=np.sqrt(np.mean(err**2,axis=(1,2))).T
    ds=1000*(err[:,1:,:,0]-err[:,:1,:,0])
    dq=np.sqrt(np.mean(ds**2,(1,2)))
    target=truth["theta"][:,2:].astype(float).copy()
    target[:,2:]=np.log(target[:,2:])
    distance=np.abs(est-target)
    actual=truth["score"]
    chosen=actual[np.arange(len(pick)),pick]
    regret=chosen-actual.min(1)
    # Comparing on/off the high sentinel settings, never interpreting a cutoff as a physical limit.
    pred_lim=est[:,2:]<np.log([100.,1.e5])
    true_lim=target[:,2:]<np.log([100.,1.e5])
    rows=np.column_stack([dq,q*1000,i,t,regret,distance,mode!=target[:,0],
                          pred_lim!=true_lim,mass,actual[:,0]-chosen])
    # Same input history commands, mechanism v3 vs v0, two preload patterns per parent.
    d=ds.reshape(-1,2,4,6,200)
    interaction=np.sqrt(((d[:,:,3]-d[:,:,0])**2).mean((-2,-1)))
    return rows,interaction


def one(args):
    root,seed,save=args
    configure(seed)
    nets=networks(root,seed)
    allx=[];cross=[];choices=[];ids=[]
    for j in range(0,256,32):
        a=batch(root,"fresh",j)
        outputs=[]
        for b in range(0,256,32):
            outputs.append(predict(root,slice_data(a,slice(b,b+32)),nets,j==0 and b==0))
        # All scoring branches are computed and their decisions are fixed before labels are opened.
        truth=labels(root,"fresh",j)
        chunk=[];scores=[];picks=[]
        for k in NAMES:
            item=[np.concatenate([o[k][l] for o in outputs]) for l in range(5)]
            u,v=metric(item,truth)
            chunk.append(u);scores.append(v);picks.append(item[1])
        allx.append(np.stack(chunk));cross.append(np.stack(scores));choices.append(np.stack(picks))
        ids.append(digest(root/"bank"/f"fresh_{j:04d}.json"))
        print("scored",seed,j,flush=True)
    path=save/f"eval_{seed}.npz"
    assert not path.exists()
    np.savez_compressed(path,metrics=np.concatenate(allx,1).astype("f"),
                        interaction=np.concatenate(cross,1).astype("f"),
                        picks=np.concatenate(choices,1).astype("u1"),inputs=ids)
    return seed


def collect(folder):
    blocks=[np.load(folder/f"eval_{s}.npz",allow_pickle=False) for s in SEEDS]
    h=blocks[0]["inputs"].tolist()
    assert all(z["inputs"].tolist()==h for z in blocks)
    x=np.stack([z["metrics"] for z in blocks])
    y=np.stack([z["interaction"] for z in blocks])
    p=np.stack([z["picks"] for z in blocks])
    for v in [x,y,p]:
        assert np.isfinite(v).all()
        for i in (1,2):np.testing.assert_array_equal(v[0,:4],v[i,:4])
    stem=folder/"p26_stats.npz"
    np.savez_compressed(stem,metrics=x,interaction=y,picks=p)
    store_json(stem.with_suffix(".json"),dict(seed=26122001,labels=list(NAMES),metrics=list(FIELDS),
                seeds=list(SEEDS),sha=digest(stem),inputs=h,hardware=False,
                fits=digest(OUT/"p26_training.json"),code=digest(Path(__file__))))
    print("PASS",x.shape,y.shape,p.shape)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        assert list(pool.map(one,[(a.root,s,a.out) for s in SEEDS]))==list(SEEDS)
    collect(a.out)
