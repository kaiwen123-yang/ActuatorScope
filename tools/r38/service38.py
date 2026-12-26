"""Measure one CPU control query, including posterior lookup and dense vetoes, after calibration."""
import sys
import time
import numpy as np
import torch as t

from core38 import D, SEEDS, LOOP, read, write, save, sha, load, signed
import stream38 as op
import planner38 as plan
import closed38 as sim
from closed38 import T, EPS, WORK, export
from episode38 import REQUEST

OUT = op.PATH
METHODS = ("joint","plain","gru","hot","full","weighted")
N = 48


def data(tag,indices):
    v = {k:x[indices]for k,x in plan.visible(tag).items()}
    _,hidden = sim.rows(tag)
    h = {k:x[indices]for k,x in hidden.items()}
    return v,h


def demo(tag,v,h):
    n = len(v["cmd"])
    y,rx,_ = sim.advance(tag,sim.begin(v,h),v["ref"][:,:T],h["z"],h["noise"][:,:T],
                         np.zeros((n,1,T),"f"))
    return y[:,0],rx[:,0]


@t.inference_mode()
def anchors(name):
    # Independent of all control groups. Fixed first seed, separate from three-seed comparisons.
    op.setup()
    seed = SEEDS[0]
    idx = np.arange(N+2)*2
    v,h = data("price",idx)
    trace,rx = demo("price",v,h)
    nets = op.models(name,seed)
    result = []
    for r in range(N+2):
        begin = time.perf_counter()
        live = op.init(name,nets,v,r)
        warm = 1000.*(time.perf_counter()-begin)
        sensors = []
        pending = []
        for now in range(T):
            if now in REQUEST:
                ref = v["ref"][r,now:T]
                a = np.zeros(len(ref),"f")
                first = int((now//4+r)%2)
                trials = {}
                for mode in (first,1-first):
                    start = time.perf_counter()
                    command,wave,checks = live.consult(ref,a,4,"mean",bool(mode))
                    trials[mode] = (command,wave,checks,1000.*(time.perf_counter()-start))
                assert trials[0][0]==trials[1][0]
                np.testing.assert_array_equal(trials[0][1],trials[1][1])
                pending.append([now,trials[0][0],trials[1][2],trials[0][3],trials[1][3]])
            start = time.perf_counter()
            live.observe(trace[r,now,0],rx[r,now])
            sensors.append(1000.*(time.perf_counter()-start))
        if r>=2:
            result.append((warm,pending,sensors))
        if r%8==1:
            print(name,r-1,"complete",flush=True)
    p = OUT/f"clock_{name}.npz"
    save(p,initial=np.array([x[0]for x in result]),times=np.array([x[1]for x in result]),
         observe=np.array([x[2]for x in result]))
    write(p.with_suffix(".json"),dict(rows=len(result),queries=4*N,method=name,seed=seed,
               signatures=signed(__file__,op.__file__,op.native.__file__,op.api.__file__,plan.__file__),
               sha=sha(p)))


@t.inference_mode()
def cross(names):
    """Compare CPU streaming and GPU prefix recomputation on the same actual inputs."""
    op.setup()
    plan.frozen.setup()
    v,h = data("pilot_shift",np.array([0,2,4,6]))
    trace,rx = demo("pilot_shift",v,h)
    results = []
    for name in names:
        gpu = plan.make(name,6101)
        cpu = op.models(name,6101)
        streams = [op.init(name,cpu,v,i) for i in range(4)]
        u,b = v["cmd"].copy(),v["packet"].copy()
        fit = {k:a for k,a in v.items() if k.startswith("fit_")}
        gaps = []
        for now in range(9):
            if now in (0,1,4,8):
                ref = v["ref"][:,now:T].copy()
                offsets = np.zeros_like(ref,dtype="f")
                _,dec,_ = plan.solve(name,gpu,u,b,fit,ref,offsets,4,"mean")
                snap = plan.snapshot(name,gpu,u,b,fit)
                trial = sim.static_menu(ref,offsets,4)[:,:3].copy()
                path,w = snap.preview(plan.bank.tensor(ref),plan.bank.tensor(trial))
                y = (path*w[:,None,:,None,None]).sum(2).cpu().numpy()
                for i,live in enumerate(streams):
                    origin = live.point()
                    p,r = origin.preview(t.from_numpy(ref[i:i+1]),t.from_numpy(trial[i:i+1]))
                    prediction = (p*r[:,None,:,None,None]).sum(2)[0].numpy()
                    assert np.isfinite(prediction).all()
                    action = live.consult(ref[i],offsets[i],4,"mean",True)[0]
                    err = abs(prediction-y[i])
                    gaps.append([now,action!=int(dec[i,0]),err[:,0].max(),err[...,4].max(),err[...,5].max(),
                                 err[...,6].max()])
            for i,m in enumerate(streams):
                m.observe(trace[i,now,0],rx[i,now])
            u = np.column_stack([u,trace[:,now,0]])
            b = np.concatenate((b,rx[:,now:now+1]),1)
        a = np.array(gaps)
        result = dict(method=name,queries=len(a),different=int(a[:,1].sum()),first_max=float(a[:,2].max()),
                      q_max_mrad=float(a[:,3].max()*1000),shaft_max_Nm=float(a[:,4].max()),
                      current_max_A=float(a[:,5].max()))
        print(result,flush=True)
        results.append(result)
    write(OUT/("cross_"+names[0]+".json"),results)


def timing_table():
    rows = []
    for name in METHODS:
        p = OUT/f"clock_{name}.npz"
        rec = read(p.with_suffix(".json"))
        assert sha(p)==rec["sha"] and rec["queries"]==4*N
        x = load(p)
        for kind,val in [("history",x["initial"]),("observation",x["observe"]),("all",x["times"][...,3]),
                         ("pruned",x["times"][...,4])]:
            rows.append(dict(method=name,stage=kind,n=val.size,mean_ms=val.mean(),p50_ms=np.median(val),
                             p95_ms=np.quantile(val,.95),max_ms=val.max(),above20=int((val>20).sum()),
                             above80=int((val>80).sum()),dense_candidates=float(x["times"][...,2].mean())
                             if kind=="pruned" else ""))
    export(OUT/"timing.csv",rows)


if __name__=="__main__":
    if sys.argv[1]=="cross":
        cross(sys.argv[2:] or METHODS)
    elif sys.argv[1]=="table":
        timing_table()
    else:
        anchors(sys.argv[1])
