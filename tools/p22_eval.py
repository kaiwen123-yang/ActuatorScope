"""Score only frozen weights. No access to device interfaces or evaluation during fitting."""
from pathlib import Path
import sys
import hashlib
import json
import torch
import numpy as np
from p19_bench import digest,store_json
from p21_data import read,FEATURES
from p21_eval import measures,prior
from p21_train import ordering,SEEDS,STEPS
from fork.p21_model import Actuator
from p22_fit import Conditional,config,KINDS,HERE
from p22_fresh import tag,SEED
from p21_gate import make


def load_models(root):
    cfg=config(root)
    runs=[]
    nets={"grid":None}
    out=HERE.parent/"results"
    base=json.loads((out/"p21_receipt.json").read_text())
    gate=json.loads((out/"p21_gate.json").read_text())
    assert cfg["data"]==base["cfg"]["data"]
    for kind in ("p21_guided","p21_gru","p21_gru_gate",*KINDS):
        for seed in SEEDS:
            old=kind.startswith("p21_")
            use_gate=kind=="p21_gru_gate"
            k=kind.removeprefix("p21_")
            name=f"base_{k}_{seed}"
            folder=(root/"gates" if use_gate else root if old else root/"p22")/"run"/name
            rec=json.loads((folder/"done.json").read_text())
            path=folder/"final.pt"
            assert rec["steps"]==rec["history"][-1][0]==STEPS and rec["sha"]==digest(path)
            order=hashlib.sha256(ordering(seed).tobytes()).hexdigest()
            assert rec["cfg"]["order"]==order
            if old:
                prev=gate["models"] if use_gate else base["runs"]
                assert next(r["sha"] for r in prev if r["name"]==name)==rec["sha"]
                net=make(k,"base",gate["cfg"]["constant"]) if use_gate else Actuator(k,"base")
            else:
                assert rec["cfg"]==dict(name=name,order=order,settings=cfg)
                net=Conditional(kind)
            assert rec["params"]==sum(v.numel() for v in net.parameters())
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            label=f"{kind}_{seed}"
            nets[label]=net.cuda().eval()
            runs.append(dict(label=label,order=order,sha=rec["sha"],params=rec["params"],
                             steps=STEPS,old=old))
    assert len({r["sha"] for r in runs})==36
    return nets,runs,cfg


def batches(root,view,hashes):
    labels=("ref","score","theta","y")
    if view=="mixed":
        a=read(root,"dev",[*FEATURES,*labels,"key"])
        keys=np.array([[19122002,i,h,k] for i in range(256) for h in range(2)
                       for k in range(4) for _ in range(4)])
        np.testing.assert_array_equal(a["key"],keys)
        for start in range(0,8192,128):
            yield {k:v[start:start+128] for k,v in a.items() if k!="key"}
        return
    for start in range(0,256,32):
        path=root/"p22/fresh"/f"batch_{start:04d}.npz"
        h=digest(path)
        assert json.loads(path.with_suffix(".json").read_text())==dict(tag=tag(start),sha=h)
        hashes[path.name]=h
        with np.load(path,allow_pickle=False) as f:
            keys=np.array([[SEED,i,h0,k] for i in range(start,start+32) for h0 in range(2) for k in range(4)])
            np.testing.assert_array_equal(f["key"],keys)
            a={k:f[k] for k in labels}
            if view=="hz50":
                second=root/"p22/hz50"/path.name
                sig=dict(code=digest(HERE/"p22_sparse.py"),source=h)
                hh=digest(second)
                assert json.loads(second.with_suffix(".json").read_text())==dict(sig=sig,sha=hh)
                hashes["hz50_"+path.name]=hh
                with np.load(second,allow_pickle=False) as g:
                    a.update({k:g[k] for k in FEATURES})
                np.testing.assert_array_equal(a["rx"][:,4::20,[0,1,5]],f["slow_rx"][:,4::20,[0,1,5]])
                assert (a["rx"][:,:,4]==0).sum()==12*256
            else:
                a.update({k:f[view+"_"+k] for k in FEATURES})
        for i in (0,128):
            yield {k:v[i:i+128] for k,v in a.items()}


@torch.inference_mode()
def main(root):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.08)
    nets,runs,cfg=load_models(root)
    print("validated 27 new and 9 previous fits",flush=True)
    result=dict(names=np.array(list(nets)))
    hashes={}
    for panel in ("mixed","rotor","slow","hz50"):
        stats=[]; picks=[]; visible=[]
        for a in batches(root,panel,hashes):
            x={k:torch.tensor(a[k],device="cuda",dtype=torch.float32) for k in FEATURES}
            # Commit predictions & choices using reference only in the price function.
            ref=torch.tensor(a["ref"],device="cuda",dtype=torch.float64)
            outputs=[net(x) if net is not None else prior(x,"grid") for net in nets.values()]
            traj=torch.stack([v["y"] for v in outputs]).double()
            pick=((traj[...,0]-ref[None,:,None,:])**2).mean(-1).argmin(-1)
            theta=torch.stack([v["theta"] for v in outputs])
            b={k:torch.tensor(a[k],device="cuda",dtype=torch.float64 if k=="score" else torch.float32)
               for k in ("score","theta","y")}
            m=measures(traj.flatten(0,1),pick.flatten(),theta.flatten(0,1),
                       {k:v.repeat((len(nets),)+(1,)*(v.ndim-1)) for k,v in b.items()})
            m=m.view(len(nets),128,14)
            m[:,:,[0,3]]*=1000.
            m[:,:,8]*=.003
            m[:,:,10]*=1.5
            stats.append(m[:,:,[0,1,2,3,7,8,10]].float().cpu().numpy())
            picks.append(pick.byte().cpu().numpy())
            visible.append(np.stack([(a["rx"][:,:,4]==0).sum(1),
                                     outputs[10]["gate"].mean(1).cpu().numpy()],1))
        result[panel]=np.concatenate(stats,1)
        result[panel+"_choice"]=np.concatenate(picks,1)
        result[panel+"_evidence"]=np.concatenate(visible).astype("f")
        assert np.isfinite(result[panel]).all()
        print("done",panel,result[panel].shape,flush=True)
    path=root/"p22/scored/p22_stats.npz"
    assert not path.exists()
    np.savez_compressed(path,**result)
    scripts={k:digest(HERE/k) for k in ["p22_eval.py","p22_fit.py","p22_fresh.py","p22_sparse.py",
                                          "p21_eval.py","p21_gate.py","p21_score.py"]}
    store_json(path.with_suffix(".json"),dict(cfg=cfg,runs=runs,sha=digest(path),
               inputs=hashes,code=scripts,seed=SEED,real=False,realtime=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))
