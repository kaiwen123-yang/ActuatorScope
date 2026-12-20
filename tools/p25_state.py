"""Frozen state reconstruction. No path from future telemetry to the candidate parameters."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

import p21_cache as pc
from p19_bench import digest,store_json
from p22_fit import Conditional
from p24_infer import SEEDS
from p25_prepare import SETUP,integrate,reconstruct

METHODS = ("grid","full","quarter","mechanical","drive","gru","prior_only")
METRICS = ("dq_mrad","angle_mrad","iq_A","shaft_Nm","regret_mrad","state_q_mrad","state_iq_A")


def load(root,seed):
    rec = json.loads((root/"p22/scored/p22_stats.json").read_text())
    hashes = {m["label"]:m["sha"] for m in rec["runs"]}
    nets = {}
    for name in ("full","gru","prior_only"):
        path = root/f"p22/run/base_{name}_{seed}/final.pt"
        assert digest(path)==hashes[f"{name}_{seed}"]
        net=Conditional(name)
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        nets[name]=net.eval()
    return nets


def move(p,d):
    # Apply the SAME residual in the training coordinates to each existing hypothesis.
    # The latent state is NOT copied or linearly blended after changing the parameters.
    a = p.copy()
    v = d[:,None,:]
    a[...,4] = (p[...,4]+.003*v[...,0]).clip(.0033,.0087)
    a[...,15] = (p[...,15]+.4*v[...,1]).clip(.55,1.45)
    a[...,7] = np.rint(p[...,7]+1.5*v[...,2]).clip(1.,4.)
    a[...,10] = (p[...,10]+.45*v[...,3]).clip(.16,1.)
    a[...,11] = (p[...,11]*np.exp(4.*v[...,4])).clip(2.5,1.e4)
    a[...,12] = (p[...,12]*np.exp(6.*v[...,5])).clip(500.,1.e8)
    a = np.where((d==0)[:,None,:],p[:,:,pc.PS],a[:,:,pc.PS])
    new = p.copy()
    new[:,:,pc.PS] = a
    return new


@torch.inference_mode()
def propose(nets,a,check):
    # Neither candidate menu nor any new measured response is an input.
    p = a["p"]
    x = dict(params=p[:,:,pc.PS],weights=a["w"],**{k:a[k] for k in ("rx","info","raw_info")})
    x = {k:torch.tensor(v,dtype=torch.float32) for k,v in x.items()}
    # Conditional returns an auxiliary parameter head and a trajectory head. Only the former is used.
    x["world"] = torch.zeros(len(p),4,7,40,3)
    delta = {}
    for k,net in nets.items():
        y = net(x)
        delta[k] = (y["theta"]-y["center"]).double().numpy()
        if check:
            replaced = net(dict(x,world=torch.ones_like(x["world"])))
            torch.testing.assert_close(replaced["theta"],y["theta"],rtol=0,atol=0)
    d = delta["full"]
    mech = np.array([1,1,0,0,0,0])
    return dict(grid=p,full=move(p,d),quarter=move(p,d*.25),mechanical=move(p,d*mech),
                drive=move(p,d*(1-mech)),gru=move(p,delta["gru"]),prior_only=move(p,delta["prior_only"]))


def rollout(lib,a,p,check=False):
    x,_ = reconstruct(lib,a["rx"],p)
    n = len(x)
    def branches(order):
        cmd = a["plan"][:,order,:].repeat(4,0)
        gain = a["gain"][:,order].repeat(4,0)
        z,_,q = integrate(lib,x.reshape(-1,19),p.reshape(-1,16),cmd,gain)
        twist = z[...,0]-z[...,2]
        gap = p[...,6].reshape(-1,1,1)
        eng = np.where(gap>0,np.tanh(twist/gap.clip(1e-15)),1.)
        tau = 160.*(twist-gap*eng)+.28*eng**2*(z[...,5]-z[...,8])
        data = np.stack([q,z[...,1],tau],axis=-1).reshape(n,4,7,200,3)
        return (data*a["w"][:,:,None,None,None]).sum(1)
    pred = branches(np.arange(7))
    if check:
        j = [0,5,4,2,3,1,6]
        np.testing.assert_array_equal(pred[:,j],branches(j))
    pick = np.argmin(((pred[...,0]-a["ref"][:,None,:])**2).mean(-1),axis=1)
    return pred,pick,x


def measure(item,origin,target):
    y,pick,x = item
    e = y-target["y"]
    delta = e[:,1:,:,0]-e[:,:1,:,0]
    q,i,t = np.sqrt((e**2).mean((1,2))).T
    score = target["score"]
    regret = score[np.arange(len(x)),pick]-score.min(1)
    change = np.sqrt(((x-origin)**2).mean(1))
    return np.column_stack([1000*np.sqrt((delta**2).mean((1,2))),1000*q,i,t,regret,
                            change[:,2]*1000,change[:,4]])


def evaluate(w,folder,out,seed):
    nets = load(w,seed)
    lib = pc.native(folder)
    rows,records = [],[]
    for start in range(0,256,32):
        path = folder/f"batch_{start:04d}.npz"
        label = folder/f"labels_{start:04d}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["cfg"]==SETUP and meta["sha"]==digest(path)
        with np.load(path,allow_pickle=False) as f:
            a = {k:f[k] for k in f.files}
        assert set(a)=={"p","w","rx","info","raw_info","gain","plan","ref"}
        pp = propose(nets,a,start==0)
        assert tuple(pp)==METHODS
        np.testing.assert_array_equal(move(a["p"],np.zeros((256,6))),a["p"])
        decisions = {k:rollout(lib,a,p,start==0 and k=="full") for k,p in pp.items()}
        # Labels first opened AFTER all seven deployable choices are locked for this shard.
        assert meta["target"]==digest(label)
        with np.load(label,allow_pickle=False) as f:
            z = {k:f[k] for k in f.files}
        expected = [[25122001,i,h,v] for i in range(start,start+32) for h in range(2) for v in range(4)]
        np.testing.assert_array_equal(z["key"],expected)
        origin=decisions["grid"][2]
        all_scores=[measure(v,origin,z) for v in decisions.values()]
        # Privileged diagnostic, isolated from the predictions above. Six true parameters only.
        privileged=a["p"].copy()
        privileged[:,:,pc.PS]=z["theta"][:,None]
        all_scores.append(measure(rollout(lib,a,privileged),origin,z))
        val=np.stack(all_scores)
        assert np.isfinite(val).all() and val.min()>=0
        rows.append(val)
        records.append([meta["sha"],meta["target"]])
        print("done",start,seed,flush=True)
    file=out/f"state_{seed}.npz"
    assert not file.exists()
    np.savez_compressed(file,values=np.concatenate(rows,axis=1))
    store_json(file.with_suffix(".json"),dict(seed=seed,sources=records,sha=digest(file)))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--seed",type=int,choices=SEEDS)
    a=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.seed is not None:
        evaluate(a.work,a.folder,a.out,a.seed)
        return
    arrays = []
    for s in SEEDS:
        path = a.out/f"state_{s}.npz"
        r=json.loads(path.with_suffix(".json").read_text())
        assert r["seed"]==s and r["sha"]==digest(path)
        if arrays:
            assert r["sources"]==sources
        sources=r["sources"]
        arrays.append(np.load(path,allow_pickle=False)["values"])
    x=np.stack(arrays)
    for m in [0,-1]:
        np.testing.assert_array_equal(x[0,m],x[1,m])
        np.testing.assert_array_equal(x[0,m],x[2,m])
    file=a.out/"p25_state.npz"
    assert not file.exists()
    np.savez_compressed(file,scores=x.astype("f"))
    files = [Path(__file__),Path(__file__).with_name("p25_prepare.py")]
    store_json(file.with_suffix(".json"),dict(sha=digest(file),methods=[*METHODS,"truth6"],metrics=METRICS,
            setup=SETUP,sources=sources,seeds=list(SEEDS),hardware=False,code={f.name:digest(f) for f in files}))
    print("PASS",x.shape)


if __name__=="__main__":
    main()
