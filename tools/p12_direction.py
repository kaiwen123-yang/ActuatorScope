"""Fixed signed head counterfactuals. Diagnose sign, scale and choice after P12 results."""

import numpy as np
import torch
from p11_fork import rms
from p12_gate import table,digest
from p12_probe import arrays
from p12_evaluate import models,measure
from p12_learn import predictions,Router,build,SEEDS,data
from p12_identify import data as generate


def analyze(raw,ref,target,panel):
    # The tensors in raw and ref contain no true physical parameters or labels.
    signed = [(s,src) for k,s,src,_ in models() if k=="signed"]
    x = build(raw,"signed")
    assert len(signed)==3
    out = {}
    coeff = []
    for seed,src in signed:
        m = Router("signed").cuda().eval()
        state = torch.load(src/"last.pt",map_location="cpu",weights_only=True)
        m.load_state_dict(state["model"])
        coeff.append(m.strength.tanh().item())
        # The transfer stencil and trained bias are separated. Only the
        # indicated input to the readout changes at inference time.
        for variant in ("factual","no_signed","reverse_sign","no_bias","uniform_weights"):
            d = list(x)
            if variant=="no_signed":
                d[-1] = torch.zeros_like(d[-1])
            elif variant=="reverse_sign":
                d[-1] = -d[-1]
            elif variant=="no_bias":
                d[-2] = torch.zeros_like(d[-2])
            elif variant=="uniform_weights":
                # Last in loop, reset for the next seed.
                torch.nn.init.zeros_(m.mix.weight)
                torch.nn.init.zeros_(m.mix.bias)
                d[2] = torch.zeros_like(d[2])
            y,j,w = predictions(m,(*d,ref.new_empty(len(ref),0),ref))
            out.setdefault(variant,[]).append((y.astype(float),j.astype(float)))
    ref = ref.cpu().numpy().astype(float)
    j = rms(target-ref[:,None])
    n = len(j)//8
    draws = np.random.default_rng(111217).integers(n,size=(10000,n))
    matrix = np.bincount((draws+n*np.arange(10000)[:,None]).ravel(),minlength=draws.size).reshape(draws.shape)/n
    rows = []
    def avg(x):
        return np.mean([e.reshape(n,8).mean(1) for e in x],axis=0)
    for variant,results in out.items():
        metrics = [measure(y,s,j,ref,target) for y,s in results]
        merged = {k:avg([q[k] for q in metrics]) for k in metrics[0]}
        merged["cost_minus_path"] = merged["regret"]-merged["mean_path_regret"]
        if variant=="factual":
            reference = merged
        flips = [int((s.argmin(1)!=a[1].argmin(1)).sum()) for (_,s),a in zip(results,out["factual"])]
        for k,xv in merged.items():
            delta = xv-reference[k]
            lo,hi = np.quantile(matrix@delta,[.025,.975])
            left,right = np.quantile(matrix@xv,[.025,.975])
            rows.append(dict(panel=panel,variant=variant,metric=k,parents=n,histories=len(target),
                        mean=xv.mean(),lo=left,hi=right,change=delta.mean(),delta_lo=lo,delta_hi=hi,
                        flips="|".join(map(str,flips)),gain="|".join(f"{v:.6f}" for v in coeff)))
    return rows


def main():
    torch.set_num_threads(1)
    raw,(y,r) = data("validation")
    rows = analyze(raw,r,y.cpu().numpy().astype(float),"P11")
    del raw,y,r
    target = np.concatenate([generate(np.arange(i,i+32),True)[1]["y"]
                             for i in range(1024,1536,32)])*1000
    for lag in (0,16,24):
        raw,r = arrays(lag)
        rows.extend(analyze(raw,r,target,"P12_"+str(lag)))
        print("completed",lag,flush=True)
        del raw,r
    table("direction",rows)


if __name__=="__main__":
    main()
