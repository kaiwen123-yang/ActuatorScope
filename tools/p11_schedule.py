"""P11V: cost of not having a committed pending command schedule. Offline only."""
import json
from pathlib import Path
import numpy as np
import torch

from fork.model import ForkFormer
from p11_family import H, WORK, load, design, menus, digest, simulate
from p11_physics import select, refine, tape
from p11_train import RUN, SEEDS, predict
from p11_fork import rms
from p11_tasks import table
from p11_decide import IDX, group, interval, hash_arrays
from p11_dag import record, locked, now


def prefix(rx, committed, k):
    out = np.repeat(rx[:,k-1:k],H,axis=1)
    out[:,:k] = rx[:,:k]
    out[:,k:,2] = 0.
    out[:,k:,3] += np.arange(1,H-k+1)*.001
    out[:,k:,4] = 1.
    if committed is not None:
        out[:,k:,0] = committed
    return out


def locked_plan(visible):
    # The synthetic scheduler (never the predictor) reconstructs its preissued
    # history directly from exogenous waveform design, not post-cut telemetry.
    schedule = []
    for i in range(128):
        u,_,ref,_,_,_,rotation = design(i+512)
        if i%4==3:
            ix = slice(8*i,8*i+8)
            h = visible["rx"][ix].copy()
            h[:,177:,1] = 42.
            m,g = menus(ref,4,h,0.,rotation)
            np.testing.assert_array_equal(m,visible["plan"][ix])
        schedule.append(u)
    design_u = np.concatenate(schedule)
    np.testing.assert_array_equal(design_u,visible["rx"][:,:,0])
    return design_u


def forecast(nets, h, plan, gains, ref):
    n = len(h)
    bank = select(h,"known",4)
    bank[::4] = refine(h,bank[::4])
    repeat = lambda a:np.repeat(a,4,0)
    phy = tape(repeat(h),bank,repeat(plan),repeat(gains))
    p = {k:v.reshape(n,4,*v.shape[1:]).astype("f") for k,v in phy.items()}
    scale = [.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1]
    b = p["base"]*1000
    features = [h[:,-120:],np.zeros((n,80)),p["state"]/scale,p["score"],p["innovation"],
                p["A"],p["B"],p["events"],b]
    d = tuple(torch.as_tensor(a,dtype=torch.float32) for a in features)
    ys = [predict(m,d)[0] for m in nets]
    weight = 1/(1+10*p["score"])
    w = weight/weight.sum(1,keepdims=True)
    costs = rms(b-1000*ref[:,None,None])
    all_costs = [costs[:,0], (costs*w[:,:,None]).sum(1)]
    all_costs += [rms(y-1000*ref[:,None]) for y in ys]
    return np.stack(all_costs,1)


def run():
    torch.set_num_threads(3)
    visible = load("validation")
    schedule = locked_plan(visible)
    nets,weights = [],[]
    for seed in SEEDS:
        folder = RUN/f"fork_{seed}_20000"
        marker = json.loads((folder/"train.done").read_text())
        weight = folder/"best.pt"
        assert digest(weight)==marker["outputs"]["best.pt"] and marker["exit_code"]==0
        m = ForkFormer()
        m.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["model"])
        nets.append(m.eval())
        weights.append(digest(weight))
    work = WORK/"schedule"
    work.mkdir(exist_ok=True)
    sig = dict(weights=weights,data=digest(WORK/"validation.npz"),torch=str(torch.__version__),
               code={f:digest(Path(__file__).parent/f) for f in ("p11_schedule.py","p11_family.py",
                    "p11_step.cpp","p11_physics.py","fork/model.py")})
    rx = visible["rx"]
    out,labels = {},["G0","mix4_cost",*map(str,SEEDS)]
    for lead in (1,5,12,17):
        k = H+1-lead
        for mode in (("held",) if lead==1 else ("held","precommitted")):
            key = f"{lead}_{mode}"
            meta = dict(sig,key=key)
            arr = work/(key+".npy")
            flag = arr.with_suffix(".done")
            if flag.exists():
                assert json.loads(flag.read_text())==dict(meta,output=digest(arr))
                out[key] = np.load(arr,allow_pickle=False)
                continue
            suffix = None if mode=="held" else schedule[:,k:].copy()
            h = prefix(rx,suffix,k)
            poison = rx.copy()
            poison[:,k:] = np.nan
            np.testing.assert_array_equal(h,prefix(poison,suffix,k))
            assert np.isfinite(h).all()
            batches = []
            for i in range(0,len(h),64):
                record(work/"heartbeat.json",dict(meta,last=i,time=now()))
                s = slice(i,i+64)
                batches.append(forecast(nets,h[s],*(visible[c][s] for c in ("plan","gain","ref"))))
            out[key] = np.concatenate(batches)
            np.save(arr,out[key])
            flag.write_text(json.dumps(dict(meta,output=digest(arr))))
            print(key,hash_arrays(out[key]),flush=True)
    # Check the full-observation reference before scoring any ablations.
    for j,seed in enumerate(SEEDS):
        with np.load(RUN/f"fork_{seed}_20000"/"validation.npz") as s:
            verified = rms(s["y"]-1000*visible["ref"][:,None])
            np.testing.assert_allclose(verified,out["1_held"][:,j+2],rtol=3e-5,atol=3e-4)
            assert np.array_equal(verified.argmin(1),out["1_held"][:,j+2].argmin(1))
    with np.load(WORK/"validation.npz") as d:
        J = 1000*rms(d["labels"]-d["ref"][:,None])
    scores = {}
    for key,cost in out.items():
        scores[key] = J[IDX[:,None],cost.argmin(2)]
    rows = []
    for key,loss in scores.items():
        lead,mode = key.split("_")
        for i,name in enumerate(labels+["fork_mean"]):
            fn = lambda x:x[:,i] if i<len(labels) else x[:,2:].mean(1)
            diff = group(fn(loss-scores["1_held"]))
            pair = group(fn(loss-scores[lead+"_held"]))
            a,b = interval(diff)
            c,d = interval(pair)
            rows.append(dict(lead_ms=lead,permission=mode,model=name,parents=128,histories=1024,
                        tracking_mrad=fn(loss).mean(),regret_mrad=(fn(loss)-J.min(1)).mean(),
                        changed_vs_full=fn(out[key].argmin(2)!=out["1_held"].argmin(2)).sum(),
                        delta_vs_full=diff.mean(),full_lo=a,full_hi=b,delta_vs_held=pair.mean(),
                        held_lo=c,held_hi=d,forecast_sha=hash_arrays(out[key])))
            if name=="fork_mean":
                print(key,fn(loss).mean(),diff.mean(),pair.mean(),c,d)
    table("schedule",rows)


if __name__=="__main__":
    with locked(WORK/"schedule"):
        run()
