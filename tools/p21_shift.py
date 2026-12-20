"""Replay frozen P21 models on the two paired P19 L2 friction variants (development only)."""
from pathlib import Path
import json
import argparse
import numpy as np
from p19_bench import digest,store_json,require
from p19_inputs import inputs,targets
from p21_cache import native,predict,SIG
from p21_data import FEATURES

SPLITS=("stress_ref","stress")
METHODS=("guided","matched","plain","gru")
SEEDS=(5101,5102,5103)
TAGS=("grid",*("base_"+k for k in METHODS),"gate_gru_gate",*("vote_"+k for k in METHODS))


def pack(source,dest):
    dest.mkdir(parents=True,exist_ok=True)
    for split in SPLITS:
        for j in range(0,256,32):
            path=dest/f"{split}_{j}.npz"
            x,key=inputs(source,split,j)
            assert (key[:,0]==19122003).all()
            y=targets(source,split,j,key)
            values=np.stack((y["q_rad"],y["iq_A"],y["shaft_Nm"]),-1)
            score=1000*np.sqrt(((values[...,0]-x["ref"][:,None])**2).mean(2))
            np.savez_compressed(path,rx=x["rx"],gain=x["gain"],plan=x["plan"],ref=x["ref"],
                                target=values.astype("f"),score=score,key=key)
            store_json(path.with_suffix(".json"),dict(sha=digest(path),name=split,start=j))
            print("packed",path.name,flush=True)


def load(root,split,j):
    path=root/"shift"/f"{split}_{j}.npz"
    assert json.loads(path.with_suffix(".json").read_text())==dict(sha=digest(path),name=split,start=j)
    with np.load(path,allow_pickle=False) as f:
        v={k:f[k] for k in f.files}
    expected=[(19122003,i,h,u) for i in range(j,j+32) for h in range(2) for u in range(4)]
    np.testing.assert_array_equal(v["key"],expected)
    return v,digest(path)


def cache(root,worker,jobs):
    e=native(root)
    tasks=[(k,j,a) for k in SPLITS for j in range(0,256,32) for a in range(0,256,64)]
    for split,j,a in tasks[worker::jobs]:
        folder=root/"shift_features"
        folder.mkdir(exist_ok=True)
        dest=folder/f"{split}_{j+a//8}.npz"
        z,signature=load(root,split,j)
        if not dest.with_suffix(".json").exists():
            sl=slice(a,a+64)
            features=predict(e,z["rx"][sl],z["plan"][sl],z["gain"][sl])
            np.savez(dest,**{k:v.astype(np.float32) for k,v in features.items()})
            store_json(dest.with_suffix(".json"),dict(sha=digest(dest),source=signature,sig=SIG))
        assert json.loads(dest.with_suffix(".json").read_text())==dict(sha=digest(dest),source=signature,sig=SIG)
        print(split,j+a//8,"PASS",flush=True)


def evaluate(root,out):
    import torch
    from fork.p21_model import Actuator
    from p21_worldvote import Voter
    from p21_gate import make
    from p21_eval import prior
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.06)
    models=[]
    names=[]
    checks=[]
    receipts=[json.loads((out/n).read_text()) for n in ("p21_receipt.json","p21_gate.json","p21_vote.json")]
    for tag in TAGS:
        if tag=="grid":
            names.append(tag)
            models.append(None)
            continue
        typ,kind=tag.split("_",1)
        for seed in SEEDS:
            name=f"base_{kind}_{seed}"
            if typ=="base":
                net=Actuator(kind,"base")
                sub=root
                meta=receipts[0]["runs"]
            elif typ=="gate":
                net=make(kind,"base",receipts[1]["cfg"]["constant"])
                sub=root/"gates"
                meta=receipts[1]["models"]
            else:
                net=Voter(kind,"base")
                sub=root/"vote"
                meta=receipts[2]["models"]
            file=sub/"run"/name/"final.pt"
            require(next(m["sha"] for m in meta if m["name"]==name)==digest(file),"weight changed")
            net.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
            models.append(net.cuda().eval())
            checks.append(digest(file))
            names.append(tag+"_"+str(seed))
    report={"names":np.array(names)}
    hashes=[]
    for split in SPLITS:
        groups=[]
        for j in range(0,256,32):
            z,sha=load(root,split,j)
            hashes.append(sha)
            if split=="stress":
                old,_=load(root,"stress_ref",j)
                for k in ("plan","gain","ref","key"):
                    np.testing.assert_array_equal(old[k],z[k])
                np.testing.assert_array_equal(z["rx"][:,:,[0,3,4,6,7]],old["rx"][:,:,[0,3,4,6,7]])
            for a in range(0,256,64):
                p=root/"shift_features"/f"{split}_{j+a//8}.npz"
                assert json.loads(p.with_suffix(".json").read_text())==dict(sha=digest(p),source=sha,sig=SIG)
                with np.load(p,allow_pickle=False) as f:
                    x={k:torch.tensor(f[k],device="cuda") for k in FEATURES}
                sl=slice(a,a+64)
                ref=torch.tensor(z["ref"][sl],device="cuda")
                # Lock every prediction and choice before bringing outcomes into the scorer.
                with torch.inference_mode():
                    predictions=torch.stack([(net(x) if net is not None else prior(x,"grid"))["y"]
                                             for net in models]).double()
                    choice=((predictions[...,0]-ref[None,:,None,:])**2).mean(-1).argmin(-1)
                    y=torch.tensor(z["target"][sl],device="cuda")
                    error=predictions-y[None]
                    abs_err=error.square().mean((2,3)).sqrt()
                    effect=(error[:,:,1:]-error[:,:,:1]).square().mean((2,3)).sqrt()
                    actual=torch.tensor(z["score"][sl],device="cuda")
                    regret=actual[torch.arange(64,device="cuda")[None],choice]-actual.amin(1)
                    vals=torch.cat((abs_err,effect,regret[:,:,None]),2).cpu().numpy()
                    vals[:,:,[0,3]]*=1000
                    assert np.isfinite(vals).all()
                    groups.append(vals.astype("f"))
        report[split]=np.concatenate(groups,1)
        print("PASS",split,report[split].shape,flush=True)
    dest=out/"p21_shift.npz"
    require(not dest.with_suffix(".json").exists(),"refuse to overwrite")
    np.savez_compressed(dest,**report)
    store_json(dest.with_suffix(".json"),dict(sha=digest(dest),code=digest(Path(__file__)),
        weights=checks,inputs=hashes,root=19122003,parents=256,hardware=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("pack","cache","eval"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--worker",type=int,default=0)
    opt=parser.parse_args()
    if opt.action=="pack":
        pack(opt.source,opt.root/"shift")
    elif opt.action=="cache":
        assert 0<=opt.worker<opt.jobs
        cache(opt.root,opt.worker,opt.jobs)
    else:
        evaluate(opt.root,opt.root/"scored")
