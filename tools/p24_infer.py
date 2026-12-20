"""P24 frozen predictions. No new-root labels. Match P22 CUDA evaluation by default."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from p19_bench import digest, store_json
from p21_data import FEATURES
from p22_fit import Conditional
from p24_generate import CODE, CAL, NEW, VIEWS

HERE = Path(__file__).resolve().parent
KINDS = ("full","gru","prior_only","no_filter")
SEEDS = (5101,5102,5103)


def models(root):
    rec = json.loads((root/"p22/scored/p22_stats.json").read_text())
    by_label = {r["label"]:r for r in rec["runs"]}
    nets, hashes = {}, {}
    for k in KINDS:
        for s in SEEDS:
            name = f"{k}_{s}"
            folder = root/"p22/run"/("base_"+name)
            path = folder/"final.pt"
            m = json.loads((folder/"done.json").read_text())
            h = digest(path)
            assert h == by_label[name]["sha"] == m["sha"] and m["steps"]==2048
            model = Conditional(k)
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            nets[name] = model.eval()
            hashes[name] = h
    return nets, hashes


def verify_source(path,seed,i):
    m = json.loads(path.with_suffix(".json").read_text())
    assert m["tag"]==dict(seed=seed,start=i,code=CODE,views=list(VIEWS),steps=64)
    assert m["sha"]==digest(path)
    return m["sha"]


@torch.inference_mode()
def infer(d,nets):
    dev = next(iter(nets.values())).range.device
    if len(d["rx"]) > 128:
        batches = [infer({k:v[i:i+128] for k,v in d.items()},nets)
                   for i in range(0,len(d["rx"]),128)]
        return {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    x = {k:torch.from_numpy(d[k]).to(dev) for k in FEATURES}
    raw = {k:net(x) for k,net in nets.items()}
    pred = {k:v["y"][...,0].cpu().numpy().copy() for k,v in raw.items()}
    pred["grid"] = raw["full_5101"]["grid"][...,0].cpu().numpy().copy()
    return pred


def process(root,work,nets,hashes,seed,start):
    src = work/"features"/f"{seed}_{start:04}.npz"
    dst = work/"pred"/src.name
    signature = dict(source=verify_source(src,seed,start), script=digest(Path(__file__)), weights=hashes)
    if dst.with_suffix(".json").exists():
        assert json.loads(dst.with_suffix(".json").read_text())==dict(sig=signature,sha=digest(dst))
        return
    results = {}
    with np.load(src,allow_pickle=False) as z:
        keys = np.array([(seed,i,h,v) for i in range(start,start+32) for h in range(2) for v in range(4)])
        np.testing.assert_array_equal(z["key"],keys)
        for view in VIEWS:
            x = {k:z[view+"_"+k] for k in FEATURES}
            if seed==CAL and view in ("rotor","hz50"):
                group = "fresh" if view=="rotor" else "hz50"
                old = root/"p22"/group/f"batch_{start:04}.npz"
                with np.load(old,allow_pickle=False) as past:
                    for k in FEATURES:
                        np.testing.assert_array_equal(x[k],past["rotor_"+k if group=="fresh" else k])
            pred = infer(x,nets)
            if seed==CAL and start==0:
                short = {k:v[:2].copy() for k,v in x.items()}
                ix = [0,6,4,5,2,3,1]
                short["world"] = short["world"][:,:,ix]
                perm = infer(short,nets)
                for k,v in pred.items():
                    np.testing.assert_allclose(v[:2,ix],perm[k],atol=2e-6,rtol=2e-5)
            for k,v in pred.items():
                assert v.shape==(256,7,200) and np.isfinite(v).all()
                results[view+"_"+k] = v
    with dst.with_suffix(".tmp").open("wb") as tmp:
        np.savez(tmp,**results)
    dst.with_suffix(".tmp").replace(dst)
    store_json(dst.with_suffix(".json"), dict(sig=signature,sha=digest(dst)))
    print("pred",seed,start,flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("p21",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--wait",type=int,default=0,help="total seconds allowed for data arrival")
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.03)
    nets,hashes = models(a.p21)
    for net in nets.values():
        net.cuda()
    (a.work/"pred").mkdir(exist_ok=True)
    pending = [(s,j) for s in (CAL,NEW) for j in range(0,256,32)]
    if a.pilot:
        pending = pending[:1]
    until = time.monotonic()+a.wait
    while pending:
        found = [t for t in pending if (a.work/"features"/f"{t[0]}_{t[1]:04}.json").exists()]
        if not found:
            if time.monotonic() >= until:
                raise TimeoutError(pending)
            time.sleep(5)
            continue
        for seed,i in found:
            process(a.p21,a.work,nets,hashes,seed,i)
            pending.remove((seed,i))
    print("PASS 12 frozen weights",len(hashes))


if __name__=="__main__":
    main()
