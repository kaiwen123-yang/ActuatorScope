"""Post-hoc simulation, constrained to timing perturbations. No real payloads."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from p22_time_cache import EXPECTED,SCENES,NETS
from p21_data import FEATURES
from p22_fit import Conditional,HERE
from p21_eval import prior
from p19_bench import digest,store_json
from p21_train import SEEDS
from p21_score import compare


@torch.inference_mode()
def main(root):
    r=root/"p22"
    out=r/"scored"
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    torch.backends.cuda.matmul.allow_tf32=False
    assert digest(r/"timing-mask.bin")==EXPECTED
    mask=np.fromfile(r/"timing-mask.bin","u1").reshape(256,12)
    changed=mask.any(1)
    meta=json.loads((out/"p22_stats.json").read_text())
    assert digest(out/"p22_stats.npz")==meta["sha"]
    nets=[None]
    names=["grid"]
    for k in NETS:
        for s in SEEDS:
            name=f"{k}_{s}"
            p=r/"run"/("base_"+name)/"final.pt"
            assert next(m["sha"] for m in meta["runs"] if m["label"]==name)==digest(p)
            net=Conditional(k)
            net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
            nets.append(net.cuda().eval())
            names.append(name)
    with np.load(out/"p22_stats.npz") as f:
        baseline=f["hz50"][[f["names"].tolist().index(n) for n in names]][:,:,[3,4]]
    scores={"hz50":baseline}
    for scene in SCENES:
        chunks=[]
        for j in range(0,256,32):
            truth=r/"fresh"/f"batch_{j:04d}.npz"
            assert digest(truth)==meta["inputs"][truth.name]
            with np.load(r/"arrival"/f"{scene}_{j:04d}.npz") as f:
                data={k:f[k] for k in FEATURES}
            with np.load(truth) as f:
                ref=f["ref"];y=f["y"][...,0];actual=f["score"]
            for i in (0,128):
                ix=slice(i,i+128)
                x={k:torch.tensor(v[ix],device="cuda") for k,v in data.items()}
                pred=torch.stack([(net(x) if net else prior(x,"grid"))["y"][...,0] for net in nets]).double()
                choice=(pred-torch.tensor(ref[ix],device="cuda")[None,:,None]).square().mean(3).argmin(2)
                diff=pred-torch.tensor(y[ix],device="cuda")[None]
                dq=(diff[:,:,1:]-diff[:,:,:1]).square().mean((2,3)).sqrt()*1000
                cost=torch.tensor(actual[ix],device="cuda")
                regret=cost[torch.arange(128,device="cuda")[None],choice]-cost.amin(1)
                chunks.append(torch.stack((dq,regret),-1).float().cpu().numpy())
        scores[scene]=np.concatenate(chunks,1)
        if scene=="jitter":
            same=~np.repeat(changed,8)
            np.testing.assert_array_equal(scores[scene][:,same],baseline[:,same])
    # Publish only simulated losses. No hardware timings, raw values or IDs.
    p=out/"p22_arrival.npz"
    assert not p.exists()
    np.savez_compressed(p,**scores,names=np.array(names))
    store_json(p.with_suffix(".json"),dict(sha=digest(p),names=names,mask=EXPECTED,steps=0,
        use="simulated outputs; relative receiver timing only",changed_parents=int(changed.sum()),
        changed_slots=int(mask.sum()),original=meta["sha"],code={f:digest(HERE/f) for f in
        ("p22_time_cache.py","p22_time_eval.py")}))
    for k,v in scores.items():
        print(k,v[:,:,0].mean(1).round(5),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
