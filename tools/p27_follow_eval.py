"""Frozen-teacher replication and causal readout ablations, a disjoint simulated cohort."""
from concurrent.futures import ProcessPoolExecutor
import argparse,json,hashlib
import numpy as np
import torch
from pathlib import Path
from p19_bench import digest,store_json
from p26_paired import grouping
from p26_predict import fitted
from p26_train import configure
from p26_model import altered,plain_integrate,tensor,slice_data,batch
from p27_eval import load,score,mean,VIEWS,SEEDS,FIELDS
from p27_train import SCRIPTS,signature
from p27_features import simulate
from p27_model import history
import p27_follow as design
from p27_follow import FrozenControl,NEW,SEED
import p26_core as core

NAMES=("grid","longvote","vote","joint","locked",*NEW,"wrong_action","wrong_event","all_replay","transfer","constant_gate")
ROOT=Path(__file__).resolve().parents[1]


def models(x,d,s):
    old=json.loads((ROOT/"results/p27_results.json").read_text())
    nets={};r=[]
    for name in ("vote","joint","locked"):
        net,rec=load(x,d,s,name)
        assert next(c["sha"] for c in old["fits"] if c["variant"]==name and c["seed"]==s)==rec["sha"]
        nets[name]=net
    for k in NEW:
        f=d/"private"/"fits"/f"{k}_{s}"
        rec=json.loads((f/"done.json").read_text())
        assert rec["cfg"]==dict(name=k,seed=s,train=19122001,steps=1024,inputs=signature(d),
            code={**SCRIPTS,"p27_follow.py":digest(Path(design.__file__))},
            order=hashlib.sha256(grouping(s).tobytes()).hexdigest())
        assert rec["history"][-1][0]==1024 and rec["sha"]==digest(f/"final.pt")
        v=FrozenControl(NEW[k])
        v.load_state_dict(torch.load(f/"final.pt",map_location="cpu",weights_only=True))
        nets[k]=v.eval()
        r.append(dict(mode=k,seed=s,sha=rec["sha"],trace=rec["history"],order=rec["cfg"]["order"]))
    return nets,r


@torch.inference_mode()
def predict(x,d,root,a,nets,t):
    z=simulate(d,a,1)
    a["hist"]=z["hist"]
    h=history(a)
    n=len(a["p"])
    base=z["pilot"]
    w0=t(h)[0]
    old=w0.double().numpy()
    old/=old.sum(1,keepdims=True)
    guess=mean(h["prior"].double().numpy(),base)
    prior=mean(old,base)
    ones=np.ones((n,7,200))
    raw={"grid":(mean(a["w"],base[:,:4]),ones),"longvote":(prior,ones)}
    cache={}
    for name,net in nets.items():
        locked=name.startswith("locked")
        w,new,gate=net(h,tensor(z["action"]),w0 if locked else None)
        if locked:assert torch.equal(w,w0)
        w=w.double().numpy()
        w/=w.sum(1,keepdims=True)
        gate=gate.double().numpy()
        if name=="locked_no_action":
            assert np.abs(gate-gate[:,:1,:1]).max()<1e-6
        p=altered(a["extra"],new.numpy())
        paths=base if name=="vote" else np.concatenate([base[:,:4],plain_integrate(root,a,p)],1)
        start=prior if locked else guess
        raw[name]=(start+gate[...,None]*(mean(w,paths)-start),gate)
        cache[name]=(w,p,paths)
    w,p,y=cache["locked"]
    delta=mean(w,y)-prior
    g=raw["locked"][1]
    for name,blend in (("wrong_action",np.roll(g,1,axis=1)),("all_replay",ones),("constant_gate",ones*.5)):
        raw[name]=(prior+blend[...,None]*delta,blend)
    # Reuse the frozen update on top of P27 vote (not an independently trained control).
    # Match the nominal gate and posterior of that vote model, retaining a convex blend.
    vote_gate=raw["vote"][1]
    vote_w=cache["vote"][0]
    raw["transfer"]=(raw["vote"][0]+(g*vote_gate)[...,None]*mean(vote_w,y-base),g*vote_gate)
    perm=dict(h,probes=h["probes"].roll(8,dims=2))
    wx,pp,gg=nets["locked"](perm,tensor(z["action"]),w0)
    assert torch.equal(wx,w0)
    yy=np.concatenate([base[:,:4],plain_integrate(root,a,altered(a["extra"],pp.numpy()))],1)
    gg=gg.double().numpy()
    raw["wrong_event"]=(prior+gg[...,None]*(mean(w,yy)-prior),gg)
    assert set(raw)==set(NAMES)
    return {k:(q,((q[...,0]-a["ref"][:,None])**2).mean(-1).argmin(1),g) for k,(q,g) in raw.items()}


def measure(item,targets):
    y,j,g=item
    e=y-targets["y"]
    q,i,t=np.sqrt((e**2).mean((1,2))).T
    diff=1000*(e[:,1:,:,0]-e[:,:1,:,0])
    dq=np.sqrt((diff**2).mean((1,2)))
    cost=targets["score"][np.arange(len(y)),j]
    return np.column_stack([dq,1000*q,i,t,cost-targets["score"].min(1),g.mean((1,2)),
                            g.std(1).mean(1),targets["score"][:,0]-cost])


def one(job):
    x,d,out,s,view=job
    configure(s);core.ROOTS["fresh"]=SEED
    root=d/"follow"/view
    nets,receipts=models(x,d,s)
    teacher=fitted(x,"longvote",s)
    rows=[];picks=[];hashes=[]
    for j in range(0,256,32):
        a=batch(root,"fresh",j)
        hashes.append(digest(root/"bank"/f"fresh_{j:04d}.json"))
        estimates=[predict(x,d,root,slice_data(a,slice(k,k+16)),nets,teacher) for k in range(0,256,16)]
        y=core.labels(root,"fresh",j)
        for i,v in enumerate(estimates):
            targets=slice_data(y,slice(i*16,i*16+16))
            rows.append(np.stack([measure(v[k],targets) for k in NAMES]))
            picks.append(np.stack([v[k][1] for k in NAMES]))
        print(s,view,j,flush=True)
    dest=out/f"{view}_{s}.npz"
    np.savez_compressed(dest,metrics=np.concatenate(rows,1).astype("f"),picks=np.concatenate(picks,1).astype("u1"))
    return dest,receipts,hashes


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs=list(pool.map(one,[(a.x,a.d,a.out,s,v) for v in VIEWS for s in SEEDS]))
    arrays=[np.load(t[0],allow_pickle=False) for t in jobs]
    path=a.out/"p27_follow.npz"
    for i in range(3):
        assert jobs[i][1]==jobs[i+3][1]
    for j in (0,3):assert jobs[j][2]==jobs[j+1][2]==jobs[j+2][2]
    np.savez_compressed(path,**{k:np.stack([a[k] for a in arrays]).reshape(2,3,*arrays[0][k].shape)
                              for k in ("metrics","picks")})
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code={v.name:digest(v) for v in (
                Path(__file__),Path(design.__file__))},seed=SEED,methods=list(NAMES),seeds=list(SEEDS),
                fields=["dq","q","iq","shaft","regret","gate","gate_spread","anchor_gain"],
                primary=digest(ROOT/"results/p27_results.json"),models=sum([z[1] for z in jobs[:3]],[]),
                sources=jobs[0][2]+jobs[3][2],hardware=False))
    print("PASS paired follow-up root")
