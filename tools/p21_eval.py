"""D57, development root only. Decide from predictions first, then score each action."""
from pathlib import Path
import argparse
import json
import hashlib
import time
import numpy as np
import torch
from p19_bench import digest,require,store_json
from p21_data import read,FEATURES
from p21_train import settings,queue,ordering,SEEDS,STEPS
from fork.p21_model import Actuator,normalize


def verify(root):
    cfg=settings(root)
    runs=[]
    for size,kind,seed in queue():
        name=f"{size}_{kind}_{seed}"
        folder=root/"run"/name
        meta=json.loads((folder/"done.json").read_text())
        require(meta["cfg"]==dict(settings=cfg,name=name,
            order=hashlib.sha256(ordering(seed).tobytes()).hexdigest()),"settings")
        require(meta["steps"]==STEPS and meta["history"][-1][0]==STEPS and
                meta["sha"]==digest(folder/"final.pt"),"final weights")
        runs.append({k:v for k,v in meta.items() if k!="cfg"} | dict(name=name,seed=seed,kind=kind,
                    size=size,order=meta["cfg"]["order"]))
    require(len(set(r["sha"] for r in runs))==len(runs),"duplicate fits")
    return cfg,runs


def prior(x,mode):
    w=x["weights"]
    if mode=="uniform":
        w=torch.full_like(w,.25)
    elif mode=="single":
        w=torch.nn.functional.one_hot(w.argmax(-1),4).float()
    return dict(y=(w[:,:,None,None,None]*x["world"]).sum(1),weights=w,
                theta=(normalize(x["params"])*w[:,:,None]).sum(1))


def measures(y,pick,theta,b):
    diff=y-b["y"].double()
    absolute=diff.square().mean((1,2)).sqrt()
    delta=(diff[:,1:]-diff[:,:1]).square().mean((1,2)).sqrt()
    actual=b["score"]
    chosen=actual.gather(1,pick[:,None]).squeeze(1)
    regret=chosen-actual.amin(1)
    param=(theta-normalize(b["theta"])).abs()
    return torch.cat((absolute,delta,chosen[:,None],regret[:,None],param),1)


@torch.inference_mode()
def evaluate(root,outdir):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.09)
    cfg,runs=verify(root)
    print("PASS all terminal weights",len(runs),flush=True)
    keys=[*FEATURES,"ref","y","score","theta"]
    raw=read(root,"dev",keys)
    dev={k:torch.tensor(np.asarray(raw[k]),device="cuda",
                        dtype=torch.float64 if k in ("ref","score") else torch.float32) for k in keys}
    n=len(dev["rx"])
    require(n==8192 and dev["y"].shape==(n,7,200,3),"true grid")
    labels,results,choices,diagnostics=[],[],[],[]
    variants=[(k,None,None) for k in ("grid","single","uniform")]
    variants.extend((r["name"],r,None) for r in runs)
    for run in runs:
        if run["kind"]=="guided":
            for patch in ("no_bias","no_gate","shift","plain"):
                variants.append((run["name"]+"#"+patch,run,patch))
    for name,rec,patch in variants:
        labels.append(name)
        begin=time.monotonic()
        if rec is not None:
            model=Actuator(rec["kind"],rec["size"])
            model.load_state_dict(torch.load(root/"run"/rec["name"]/"final.pt",map_location="cpu",weights_only=True))
            model.cuda().eval()
            if patch is not None:
                model.encoder.kind=patch
        rows,acts,inspect=[],[],[]
        for i in range(0,n,128):
            x={k:dev[k][i:i+128] for k in FEATURES}
            ref=dev["ref"][i:i+128]
            a=prior(x,name) if rec is None else model(x)
            y=a["y"].double()
            # Identical output rule for all fitted heads and physics comparators.
            price=((y[...,0]-ref[:,None]).square().mean(-1)).sqrt()*1000.
            pick=price.argmin(1)
            b={k:dev[k][i:i+128] for k in ("y","score","theta")}
            rows.append(measures(y,pick,a["theta"],b))
            acts.append(pick)
            w=a["weights"]
            shift=(w-x["weights"]).abs().sum(1)/2
            entropy=-(w*w.clamp_min(1e-18).log()).sum(1)
            att=a.get("attention",torch.zeros(128,6,24,device=w.device))
            gate=a.get("strength",torch.zeros(128,6,device=w.device))
            energy=x["info"]
            high=energy.argmax(-1,keepdim=True)
            share=att.gather(-1,high).squeeze(-1)*(energy.sum(-1)>1e-9)
            inspect.append(torch.cat([shift[:,None],entropy[:,None],gate,share],1))
        scores=torch.cat(rows).cpu().numpy()
        scores[:,[0,3]]*=1000
        require(np.isfinite(scores).all(),"nonfinite result")
        results.append(scores.astype(np.float32))
        choices.append(torch.cat(acts).cpu().numpy().astype(np.uint8))
        diagnostics.append(torch.cat(inspect).mean(0).cpu().numpy())
        print(name,round(time.monotonic()-begin,3),flush=True)
    outdir.mkdir(exist_ok=True,parents=True)
    out=outdir/"p21_stats.npz"
    path=outdir/"p21_receipt.json"
    require(not path.exists(),"do not overwrite scores")
    # Values in diagnostics are means over all 8192 histories. No weights or raw commands are published.
    np.savez_compressed(out,names=np.array(labels),values=np.stack(results),pick=np.stack(choices),
                        routing=np.stack(diagnostics),actual=np.asarray(raw["score"]),
                        evidence=dev["info"].sum(-1).cpu().numpy())
    info=json.loads((root/"data.json").read_text())
    store_json(path,dict(cfg=cfg,sha=digest(out),evaluator=digest(Path(__file__)),runs=runs,
        splits=info["split"],metrics=["q_mrad","i_A","shaft_Nm","dq_mrad","di_A","dshaft_Nm",
        "chosen_mrad","regret_mrad","inertia","friction","delay","filter","speed","accel"],
        eval_precision="float32 inference, float64 price",evaluation_parents=256,
        archive="paired development simulation"))
    print("PASS",len(labels),n,digest(out),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    opt=cli.parse_args()
    evaluate(opt.root,opt.out)
