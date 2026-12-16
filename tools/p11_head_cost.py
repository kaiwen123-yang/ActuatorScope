"""One-sample latency and choice audit for the common residual heads on a CPU."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fork.data import tensors
from fork.model import VARIANTS, ForkFormer
from p11_dag import locked, record, now
from p11_decide import rms, interval, group, N, IDX
from p11_family import WORK, load, digest
from p11_train import RUN, fingerprint
from p11_tasks import table


def init_model(name,weights):
    model = ForkFormer(name).eval()
    ckpt = torch.load(weights,map_location="cpu",weights_only=True)
    model.load_state_dict(ckpt["model"])
    return model


@torch.inference_mode()
def time_heads(steps, folder):
    """Round-robin order to mix thermal/load drift across configs. One seed."""
    raw = load("validation")
    d = tensors("validation","cpu")
    ref = torch.tensor(1000*raw["ref"],dtype=torch.float32)
    m = {}
    sig = fingerprint()
    tag = {}
    check = {}
    for name in VARIANTS:
        src = RUN/f"{name}_5101_{steps}"
        x = json.loads((src/"train.done").read_text())
        assert x["inputs_sha"]==sig and x["exit_code"]==0
        for k in ("best.pt","validation.npz"):
            assert digest(src/k)==x["outputs"][k]
        m[name] = init_model(name,src/"best.pt")
        tag[name] = x["outputs"]["best.pt"]
        with np.load(src/"validation.npz") as a:
            check[name] = a["y"]
    signature = dict(steps=steps,seed=5101,weights=tag,inputs=sig,code=digest(Path(__file__)),
                     threads=torch.get_num_threads(),torch=str(torch.__version__))
    def one(net,i):
        begin = time.perf_counter_ns()
        y = net(*(a[i:i+1] for a in d))[0][0]
        pick = int((y-ref[i]).square().mean(-1).argmin())
        end = time.perf_counter_ns()
        return y.numpy(),pick,(end-begin)*1e-6
    for net in m.values():
        for i in range(12):
            one(net,i)
    batches = []
    for t in range(0,len(IDX),32):
        tmp = folder/f"latency_{t}.npz"
        marker = tmp.with_suffix(".done")
        if marker.exists():
            assert json.loads(marker.read_text())==dict(signature,output=digest(tmp),exit=0)
            with np.load(tmp) as f:
                batches.append(f["batch"])
            continue
        batch = np.zeros((len(m),32,4))
        for i in range(t,t+32):
            for j in np.random.default_rng([111218,i]).permutation(len(m)):
                key = VARIANTS[j]
                y,p,ms = one(m[key],i)
                expected = check[key][i]
                q = int(np.square(expected-ref[i].numpy()).mean(1).argmin())
                batch[j,i-t] = p,ms,np.abs(y-expected).max(),p!=q
        assert np.isfinite(batch).all() and (batch[:,:,1]>0).all()
        np.savez(tmp,batch=batch)
        record(marker,dict(signature,output=digest(tmp),exit=0))
        record(folder/"heartbeat.json",dict(done=t+32,time=now(),hardware=False))
        print(t+32,"/",len(IDX),flush=True)
        batches.append(batch)
    record(folder/"choices.lock",signature)
    return np.concatenate(batches,1),m


def study(steps):
    folder = RUN/f"timing_{steps}"
    with locked(folder):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        data,models = time_heads(steps,folder)
        x = load("validation",True)
        j = rms(1000*(x["labels"]-x["ref"][:,None]))
        with np.load(WORK/"validation_physics.npz") as f:
            fb = rms(f["G0"]-x["ref"][:,None]).argmin(1)
        rows = []
        for name,raw in zip(VARIANTS,data):
            use,ms,diff,flip = raw.T
            n = sum(t.numel() for t in models[name].parameters())
            for budget in (0,1,2,5):
                ready = (ms<=budget) if budget else np.ones(len(ms),bool)
                choice = np.where(ready,use,fb).astype(int)
                track = j[IDX,choice]
                change = group(track-j[IDX,fb])
                lo,hi = interval(change)
                rows.append(dict(model=name,steps=steps,seed=5101,parents=N,histories=len(ms),params=n,
                    p50_ms=np.quantile(ms,.50),p95_ms=np.quantile(ms,.95),p99_ms=np.quantile(ms,.99),
                    p999_ms=np.quantile(ms,.999),max_ms=ms.max(),max_cpu_gpu_mrad=diff.max(),
                    changed_cpu_gpu=flip.sum(),head_budget_ms=budget if budget else "unlimited",
                    timely=ready.sum(),late=(~ready).sum(),actual_switch=(choice!=use).sum(),
                    tracking_mrad=track.mean(),regret_mrad=(track-j.min(1)).mean(),
                    change_vs_G0=change.mean(),lo95=lo,hi95=hi))
        table(f"head_cost{steps}",rows)
        print("verified",len(rows),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps",type=int,choices=(2500,20000),default=2500)
    study(cli.parse_args().steps)
