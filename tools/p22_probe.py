"""Post-hoc intervention: change only the trajectory correction, no updates."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from p21_eval import prior
from p21_data import FEATURES
from p19_bench import digest,store_json
from p22_fit import Conditional
from p22_eval import batches,SEEDS,HERE

PANELS=("rotor","slow","hz50","mixed")
MODES=("grid","full","frozen_no_filter","frozen_filter_only","prior_only","prior_only_no_filter")


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.05)
    out=root/"p22/scored"
    meta=json.loads((out/"p22_stats.json").read_text())
    hashes={}
    models={}
    for k in ("full","prior_only"):
        models[k]=[]
        for seed in SEEDS:
            label=f"{k}_{seed}"
            file=root/"p22/run"/("base_"+label)/"final.pt"
            assert digest(file)==next(r["sha"] for r in meta["runs"] if r["label"]==label)
            model=Conditional(k)
            model.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
            models[k].append(model.eval().cuda())
    report=dict(modes=np.array(MODES))
    for panel in PANELS:
        parts=[]
        for a in batches(root,panel,hashes):
            x={k:torch.tensor(a[k],device="cuda",dtype=torch.float32) for k in FEATURES}
            grid=prior(x,"grid")["y"]
            ref=torch.tensor(a["ref"],device="cuda",dtype=torch.float64)
            bundle=[]
            for j in range(3):
                predictions=[grid]
                for k in ("full","prior_only"):
                    r=models[k][j](x)
                    w=(r["weights"][:,:,None,None,None]*x["world"]).sum(1)
                    predictions.extend([r["y"],w])
                    if k=="full":
                        predictions.append(grid+(r["y"]-w))
                q=torch.stack(predictions)[...,0].double()
                choice=((q-ref[None,:,None,:])**2).mean(-1).argmin(-1)
                err=q-torch.tensor(a["y"][...,0],device="cuda")[None]
                dq=(err[:,:,1:]-err[:,:,:1]).square().mean((-1,-2)).sqrt()*1000.
                score=torch.tensor(a["score"],device="cuda")
                regret=score[torch.arange(128,device="cuda")[None],choice]-score.amin(1)
                bundle.append(torch.stack([dq,regret],-1).float().cpu().numpy())
            parts.append(np.stack(bundle))
        report[panel]=np.concatenate(parts,axis=2)
        print("replayed",panel,flush=True)
    assert hashes==meta["inputs"]
    file=out/"p22_probe.npz"
    assert not file.exists()
    np.savez_compressed(file,**report)
    store_json(file.with_suffix(".json"),dict(source=digest(out/"p22_stats.json"),
        sha=digest(file),code=digest(Path(__file__)),modes=list(MODES),hardware=False))


if __name__=="__main__":
    run(Path(sys.argv[1]))
