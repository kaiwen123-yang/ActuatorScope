"""Resumable CUDA training over disjoint parents. No test or calibration targets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from fork.data import tensors
from fork.model import ForkFormer, VARIANTS, loss
from p11_family import WORK, ROOT, digest
from p11_dag import locked, record, now

RUN = WORK.parent/"train"
SEEDS = (5101,5102,5103)
BATCH = 32
INTERVAL = 500


def fingerprint():
    files = [Path(__file__),ROOT/"tools/fork/data.py",ROOT/"tools/fork/model.py"]
    for split in ("train","validation"):
        files.extend(WORK/f"{split}{suffix}.npz" for suffix in ("","_physics","_wide"))
    return hashlib.sha256("".join(digest(f) for f in files).encode()).hexdigest()


def batches(seed, steps):
    # Exactly one history per parent per update. Each 128 updates presents
    # every training history once, regardless of model and validation results.
    r = np.random.default_rng(seed)
    out = []
    while len(out)*128<steps:
        order = r.random((512,8)).argsort(1).T
        ids = np.stack([r.permutation(512) for _ in range(8)])
        out.append((8*ids+np.take_along_axis(order,ids,1)).reshape(128,BATCH))
    return np.concatenate(out)[:steps]


def checkpoint(path, obj):
    tmp = path.with_suffix(".next")
    torch.save(obj,tmp)
    tmp.replace(path)


def predict(m, d):
    with torch.inference_mode():
        m.eval()
        ys = [m(*(a[i:i+64] for a in d)) for i in range(0,len(d[0]),64)]
        return [torch.cat(a).cpu().numpy() for a in zip(*ys)]


def validate(model, data):
    y, ra, rd, w = predict(model,data[:-1])
    err = y-data[-1].cpu().numpy()
    pos = float(np.mean(np.sqrt((err**2).mean(-1))))
    dif = float(np.mean(np.sqrt(((err[:,1:]-err[:,:1])**2).mean(-1))))
    if not np.isfinite(pos+dif):
        raise FloatingPointError("non-finite validation")
    return pos,dif


def train(name, seed, train_set, val, signature, steps, folder, eager):
    cmd = f"python -Bu tools/p11_train.py --models {name} --seeds {seed} --steps {steps}"
    torch.manual_seed(seed)
    model = ForkFormer(name).cuda()
    optim = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001,
                              capturable=True,fused=True)
    schedule = batches(seed,steps)
    sample_hash = hashlib.sha256(schedule.astype("<i8").tobytes()).hexdigest()
    run = dict(model=name, seed=seed, inputs_sha=signature, sample_sha=sample_hash,
               updates=steps,batch=BATCH,eager=eager,torch_version=str(torch.__version__))
    config = hashlib.sha256(json.dumps(run,sort_keys=True).encode()).hexdigest()
    run.update(job_id=folder.name,config_sha=config,parents="0..511",val="512..639",
               hardware_feedback=False, resume_command=cmd+(" --eager" if eager else ""),
               source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),
               parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name())
    last, best = folder/"last.pt",folder/"best.pt"
    data_path = folder/"validation.npz"
    done = folder/"train.done"
    if done.exists():
        info = json.loads(done.read_text())
        if info["config_sha"]!=config:
            raise RuntimeError("config changed, use another run")
        if info["exit_code"]==0 and all(digest(folder/f)==h for f,h in info["outputs"].items()):
            print("REUSE",folder.name,flush=True)
            return
        raise RuntimeError("invalid completion marker")
    history, start, score, elapsed = [],0,float("inf"),0.
    if last.exists():
        saved = torch.load(last,map_location="cuda",weights_only=True)
        assert saved["config"]==config
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimizer"])
        history, start, score, elapsed = [saved[k] for k in ("history","step","best","elapsed")]
        print("RESUME",name,seed,start,flush=True)
    torch.cuda.reset_peak_memory_stats()
    schedule = torch.as_tensor(schedule,device="cuda")
    idx = torch.zeros(BATCH,dtype=torch.long,device="cuda")
    # Static indexing, gradients and optimizer state permit whole-step graph replay.
    def step():
        optim.zero_grad(set_to_none=True)
        d = tuple(torch.index_select(a,0,idx) for a in train_set)
        cost = loss(model,model(*d[:-1]),d[-1])
        cost.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
        optim.step()
        return torch.stack((cost.detach(),grad.detach()))
    def beat(k):
        record(folder/"heartbeat.json",dict(run,status="running",step=k,updated=now(),
               last_checkpoint=history[-1]["step"] if history else 0))
    beat(start)
    model.train()
    torch.cuda.synchronize()
    t0 = time.monotonic()
    graph = None
    # Warm-up updates are real optimizer steps, included in the stated budget.
    for i in range(start,steps):
        idx.copy_(schedule[i])
        if eager or i-start<6:
            stats = step()
        elif graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stats = step()
            # Capture records operations. Execute the recorded step exactly once.
            graph.replay()
        else:
            graph.replay()
        k = i+1
        if k%100==0 or k==steps:
            lv,grad = stats.tolist()
            if not np.isfinite(lv+grad):
                raise FloatingPointError(f"nonfinite step {k}")
            beat(k)
        if k%INTERVAL==0 or k==steps:
            pos,dif = validate(model,val)
            model.train()
            elapsed += time.monotonic()-t0
            history.append(dict(step=k,train_loss=lv,gradient=grad,seconds=elapsed,
                                validation_mrad=pos,delta_mrad=dif,
                                peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            print(name,seed,k,"position",round(pos,5),"effect",round(dif,5),
                  round(k/elapsed,1),"steps/s",flush=True)
            if pos+1.5*dif<score:
                score = pos+1.5*dif
                checkpoint(best,dict(model=model.state_dict(),step=k,config=config))
            checkpoint(last,dict(model=model.state_dict(),optimizer=optim.state_dict(),step=k,
                                 config=config,history=history,elapsed=elapsed,best=score))
            record(folder/"curve.json",history)
            t0 = time.monotonic()
    saved = torch.load(best,map_location="cuda",weights_only=True)
    assert saved["config"]==config
    model.load_state_dict(saved["model"])
    y,ra,rd,w = predict(model,val[:-1])
    np.savez(data_path,y=y,ra=ra,rd=rd,w=w)
    run.update(status="done",exit_code=0,updated=now(),step=steps,best_step=saved["step"],
               outputs={p.name:digest(p) for p in (best,last,folder/"curve.json",data_path)})
    record(done,run)
    record(folder/"heartbeat.json",run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",default=["fork"],choices=VARIANTS)
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS),choices=SEEDS)
    parser.add_argument("--steps",type=int,default=20000)
    parser.add_argument("--eager",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert args.steps>0
    torch.backends.cuda.matmul.allow_tf32 = False
    sig = fingerprint()
    tr = tensors("train","cuda",True)
    val = tensors("validation","cuda",True)
    failures = []
    for seed in args.seeds:
        for name in args.models:
            folder = RUN/f"{name}_{seed}_{args.steps}"
            with locked(folder):
                try:
                    train(name,seed,tr,val,sig,args.steps,folder,args.eager)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    record(folder/("error_"+str(time.time_ns())+".json"),
                           dict(exception=repr(e),updated=now(),inputs_sha=sig))
                    failures.append(folder.name)
            torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"failed jobs {failures}")


if __name__=="__main__":
    main()
