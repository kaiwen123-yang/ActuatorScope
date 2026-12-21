"""Generate separate prediction and decision inputs. Never give truth to either branch."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import p26_core as core
from p26_model import SEEDS,batch,tensor,slice_data,plain_integrate
from p26_train import configure
from p27_features import simulate
from p27_model import history
from p28_eval import mean,norm
from p29_bank import proposals as original
from p29_fit import infer,load
from p29_path import update
from p29_prices import RES,metrics,price
from p19_bench import digest,store_json
from p30_generate import ROOTS
from p30_pool import proposals

TRAIN=["main_dense","main_coarse","fresh1_dense","fresh2_dense","fresh3_dense"]
CAL=["rep_dense","rep_coarse","fresh4_dense"]
TEST=[k+"_"+v for k in ROOTS for v in ("dense","coarse")]
OLD={"main":29122101,"rep":29122102,**{f"fresh{j}":29122104+j for j in range(1,5)}}
BRANCHES=["vote_value","control"]
CODE={p:digest(Path(__file__).with_name(p)) for p in ("p30_features.py","p30_generate.py","p30_pool.py",
      "p29_bank.py","p29_fit.py","p29_path.py","p27_features.py","p29_prices.py")}


def where(c,t,panel):
    key,view=panel.split("_")
    core.ROOTS["fresh"]={**OLD,**ROOTS}[key]
    if key in ROOTS:return t/"new"/key/view
    return c/("more" if key.startswith("fresh") else "new")/key/view


def models(c):
    old=json.loads((RES/"p29_joint.json").read_text())["models"]
    result=[]
    for s in SEEDS:
        nets=[]
        for key in BRANCHES:
            net,report=load(c,key,s)
            assert report in old
            nets.append(net)
        result.append(nets)
    return result


def features(paths,weights,ref,sens):
    # Two forecasts tied to the same history. Candidate comparisons use predicted
    # trajectories only. The action anchor is always vote_value's expected-cost pick.
    n=len(ref);idx=np.arange(n)
    blocks=[];costs=[];scores=[]
    for y,w in zip(paths,weights):
        avg=mean(w,y)
        residual=avg[...,0]-ref[:,None]
        wc=np.sqrt(((y[...,0]-ref[:,None,None])**2).mean(-1))*1000.
        exp=np.einsum("bw,bwk->bk",w,wc)
        det=np.sqrt((residual**2).mean(-1))*1000.
        if not blocks:best=exp.argmin(1)
        d=wc-wc[idx,:,best][:,:,None]
        dm=exp-exp[idx,best,None]
        sd=np.sqrt(np.einsum("bw,bwk->bk",w,(d-dm[:,None])**2))
        win=np.einsum("bw,bwk->bk",w,(d< -1.e-6).astype(float))
        half=np.einsum("bw,bwk->bk",w,(d>1.).astype(float))
        absolute=np.sqrt(np.einsum("bw,bwk->bk",w,(wc-exp[:,None])**2))
        delta=avg-avg[idx,best,None]
        score=np.stack([exp,det],axis=-1)
        def contrast(u):return u-u[idx,best,None]
        parts=[exp,dm,det,contrast(det),exp-det,sd,win,half,d.min(1),d.max(1),absolute,
              np.sqrt((delta[...,0]**2).mean(2))*1000.,np.abs(avg[...,1]).max(2),
              np.abs(avg[...,2]).max(2),np.sqrt((delta[...,1]**2).mean(2)),
              np.sqrt((delta[...,2]**2).mean(2))]
        for lo,hi in ((0,50),(50,100),(100,200)):
            u=residual[:,:,lo:hi]
            parts.extend([contrast(np.sqrt((u*u).mean(2)))*1000.,contrast(u.mean(2))*1000.])
        blocks.append(np.stack(parts,2));costs.append(score);scores.append(avg)
    feat=np.concatenate([*blocks,sens[...,:10].mean(2),sens[...,:6].max(2)],axis=2)
    assert feat.shape==(n,7,60) and np.isfinite(feat).all()
    return feat,np.stack(costs,1),np.stack(scores,1)


@torch.inference_mode()
def run_bank(d,root,a,bank,name,nets):
    inputs=dict(a,extra=bank[name+"_extra"],errors=bank[name+"_errors"])
    z=simulate(d,inputs,1)
    h=history(dict(inputs,hist=z["hist"]))
    orig=z["pilot"];prior=mean(norm(h["prior"]),orig)
    actions=tensor(z["action"])
    output=[]
    for pair in nets:
        paths=[];weights=[]
        for mode,net in zip(BRANCHES,pair):
            w,delta,g=infer(net,h,actions)
            g=g.double().numpy()
            y=orig
            if mode=="control":
                q=plain_integrate(root,inputs,update(inputs,delta.numpy()))
                y=np.concatenate([orig[:,:4],q],1)
            paths.append(prior[:,None]+g[:,None,:,:,None]*(y-prior[:,None]))
            weights.append(norm(w))
        output.append(features(paths,weights,a["ref"],z["action"]))
    return output,orig


def evaluate_one(args):
    x,d,b,c,t,panel,j=args
    configure(5101)
    root=where(c,t,panel)
    a=batch(root,"fresh",j)
    file=t/"cache"/f"{panel}_{j:04d}.npz"
    source=digest(root/"fresh"/f"batch_{j:04d}.json")
    cfg=dict(code=CODE,panel=panel,start=j,seed=core.ROOTS["fresh"],source=source,
             parent=digest(RES/"p29_joint.json"))
    if file.with_suffix(".json").exists():
        assert json.loads(file.with_suffix(".json").read_text())==dict(cfg=cfg,sha=digest(file))
        return j
    nets=models(c)
    parts=[];banks=[]
    groups=["impact","cover","fit"] if panel in TEST else ["impact"]
    for off in range(0,256,16):
        obs=slice_data(a,slice(off,off+16))
        raw=proposals(x,b,obs["rx"],obs["p"],obs["extra"])
        if off==0:
            old=original(x,b,obs["rx"],obs["p"],obs["extra"])
            for k in ("impact","fit"):
                for field in ("index","extra","errors"):np.testing.assert_array_equal(old[k+"_"+field],raw[k+"_"+field])
        pred=[run_bank(d,root,obs,raw,k,nets) for k in groups]
        parts.append(pred);banks.append(np.stack([raw[k+"_diag"] for k in groups]))
    # Forecasts and choices are committed to memory before reading any suffix.
    truth=core.labels(root,"fresh",j)
    features0=[];choices=[];vals=[];coverage=[];grid=[]
    for i,part in enumerate(parts):
        sl=slice(16*i,16*i+16)
        y=truth["y"][sl]
        features0.append(np.stack([u[0] for u in part[0][0]]))
        choices.append(np.stack([np.stack([u[1].argmin(2) for u in pred]) for pred,_ in part]))
        vals.append(np.array([[[metrics(u[2][:,k],y) for k in range(2)] for u in pred] for pred,_ in part]))
        grid.append(metrics(mean(a["w"][sl],part[0][1][:,:4]),y))
        cv=[]
        for _,paths in part:
            err=1000.*(paths[...,0]-y[:,None,:,:,0])
            co=err[:,:,1:]-err[:,:,:1]
            cv.append(np.sqrt((co**2).mean((2,3))).min(1))
        coverage.append(np.stack(cv))
    f=np.concatenate(features0,1)
    p=np.concatenate(choices,2)
    np.testing.assert_array_equal(f[:,:,:,0].argmin(2),p[0,:,:,0,0])
    if panel not in TEST:
        key=panel.split("_")[0]
        stem="recheck" if key.startswith("fresh") else "joint"
        prev=json.loads((RES/f"p29_{stem}.json").read_text())
        pos=list(prev["roots"]).index(key) if stem=="recheck" else prev["panels"].index(panel)
        names=prev["methods"] if stem=="recheck" else prev["names"]
        with np.load(RES/f"p29_{stem}.npz",allow_pickle=False) as z:
            for l,mode in enumerate(BRANCHES):
                np.testing.assert_array_equal(p[0,:,:,l,::-1].transpose(0,2,1),
                              z["picks"][pos,:,names.index(mode),:,j*8:j*8+256])
    np.savez_compressed(file,feat=f,select=p.astype("u1"),actual=truth["score"],
            metrics=np.concatenate(vals,3).astype("f"),grid=np.concatenate(grid).astype("f"),
            best=np.concatenate(coverage,1).astype("f"),diag=np.concatenate(banks,1).astype("f"))
    store_json(file.with_suffix(".json"),dict(cfg=cfg,sha=digest(file)))
    print(panel,j,flush=True)
    return j


def data(t,panel):
    shards=[]
    for j in range(0,256,32):
        path=t/"cache"/f"{panel}_{j:04d}.npz"
        receipt=json.loads(path.with_suffix(".json").read_text())
        cfg=receipt["cfg"]
        assert cfg["code"]==CODE and cfg["panel"]==panel and cfg["start"]==j and receipt["sha"]==digest(path)
        with np.load(path,allow_pickle=False) as z:shards.append({k:z[k] for k in z.files})
    axes=dict(feat=1,select=2,actual=0,metrics=3,grid=0,best=1,diag=1)
    return {k:np.concatenate([v[k] for v in shards],axis=ax) for k,ax in axes.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t"):p.add_argument(k,type=Path)
    p.add_argument("--part",choices=["train","test","check"],required=True)
    p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    panels=TEST if a.part=="test" else TRAIN+CAL
    tasks=[(a.x,a.d,a.b,a.c,a.t,k,j) for k in panels for j in range(0,256,32)]
    if a.part=="check":evaluate_one(tasks[0])
    else:
        with ProcessPoolExecutor(a.jobs) as workers:
            assert list(workers.map(evaluate_one,tasks))==[x[-1] for x in tasks]
        print("PASS",a.part,len(tasks))
