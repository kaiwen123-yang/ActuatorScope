"""AS-P07V: synthetic unit checks, prediction preflight, then hash-gated scoring."""
import argparse
import ast
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
TOOLS, OUT, DATA = ROOT/"tools", ROOT/"results", ROOT/"local/p07"
STAMP = DATA/"score_preflight.sha256"
SOURCES = ("base", "gear", "unseen", "unseen_gear")
GAINS = np.array([0., .20, .40, .60, .85])
VIEWS, CTRL = ("nominal", "stress"), ("PI", "PD")
N, PARENTS = 1024, 64
SEEDS = (5101, 5102, 5103)
MODELS = ("wide2", "wide6", "full", "gru", "naid", "nosoft", "hard", "nogap", "plain")
POLICIES = ("zero", "value", "fixed", "random", "info")
PANEL = [(p, m) for p in POLICIES for m in (MODELS if p in ("zero","value") else ("wide2","full"))]
COMPARE = [((p,"full"),(p,m)) for p,m in PANEL if m != "full"]
COMPARE += [(("value",m),(p,m)) for p,m in PANEL if p != "value"]
FIELDS = ("regret", "friction_mae", "q_all", "centered", "pair_gap", "tracking", "cost_mae",
          "oracle", "fixed", "zero_gain", "benefit_fixed", "benefit_zero", "worse_fixed",
          "worse_zero", "miss", "q_chosen")
PRIMARY = FIELDS[:7]
TOL = 1e-7  # mrad; used only for reporting numerical ties


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rms(x):
    return np.sqrt(np.mean(x*x, axis=-1))


def digest(x, dtype, order="C"):
    return sha256(np.asarray(x, dtype=dtype).tobytes(order=order)).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(tag, rows):
    path = OUT/("p07_score"+tag+".csv")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                             for k,v in row.items()})


def source_files():
    # Include local Python imports recursively and the MATLAB generator and package.
    paths = set((ROOT/"matlab/+ascope").glob("*.m"))
    paths.update(ROOT/"matlab"/f"p07_{k}.m" for k in ("axis","probe"))
    pending = [TOOLS/f"p07_{k}.py" for k in ("score","active","net","freeze")]
    while pending:
        file = pending.pop()
        if file in paths:
            continue
        paths.add(file)
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8-sig"))):
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                target = TOOLS/(module.split(".")[0]+".py")
                if target.is_file():
                    pending.append(target)
    return sorted(paths)


def layout(rows):
    names = sorted({r["parent_id"] for r in rows})
    require(len(names)==PARENTS and len(rows)==N, "unexpected parent count")
    idx = np.full((PARENTS,4,2,2), -1, int)
    for i, r in enumerate(rows):
        p,s = names.index(r["parent_id"]), SOURCES.index(r["source"])
        z = (p, s, int(r["moving"]), ("A","B").index(r["member"]))
        require(int(r["local_column"]) == i+1 and idx[z] == -1 and z[2] in (0,1), "layout")
        idx[z] = i
    require(np.array_equal(idx.ravel(), np.arange(N)), "calibration order mismatch")
    require(len({r["trace_id"] for r in rows}) == N and
            len({r["pair_id"] for r in rows}) == N//2, "duplicate identities")
    for pair in idx.reshape(-1,2):
        require(rows[pair[0]]["pair_id"] == rows[pair[1]]["pair_id"], "A/B pairing")
    return names, idx


def issued(q, ref, cut):
    # q = histories x two controllers x five gains x 200 updates.
    before = np.concatenate([np.broadcast_to(cut[:,None,None,None], q.shape[:-1]+(1,)),
                             q[...,16:187:17]], axis=3)
    r = ref[:, None, ::17]
    pi, pd = r-before[:,0], r-before[:,1]
    diff = np.diff(pd, axis=-1, prepend=0.)
    adj = np.stack([pi+.075*np.cumsum(pi, axis=-1), pd+.55*diff], axis=1)
    return r[:,None]+GAINS[None,None,:,None]*adj


def validate_prediction(q, choice, estimate, probe, expected, ref):
    n = len(ref)
    require(q.shape == (2,n,2,5,200) and q.dtype == np.float32 and np.isfinite(q).all(), "forecast")
    require(choice.shape == (2,n,2) and choice.dtype.kind in "iu", "gain index")
    require(estimate.shape == (2,n,8) and np.isfinite(estimate).all(), "estimate")
    require(probe.shape == (2,n) and probe.dtype.kind in "iu" and np.array_equal(probe, expected),
            "probe selection")
    require(np.array_equal(q[:,:,0,0], q[:,:,1,0]), "PI and PD disagree at zero gain")
    require(np.all(q[...,0] == q[:,:,0:1,0:1,0]), "first delayed sample")
    h = sha256()
    for v in range(2):
        a = q[v].astype(float)
        require(np.array_equal(rms(a-ref[:,None,None,:]).argmin(-1),choice[v]), "wrong gain choice")
        requests = issued(a, ref, estimate[v,:,0].astype(float))
        require(np.isfinite(requests).all(), "invalid inferred requests")
        h.update(requests.astype("<f8").tobytes())
    return h.hexdigest()


def preflight():
    reg = sha256()
    def bind(path):
        raw = path.read_bytes()
        if path.suffix in (".csv",".m",".py"):
            raw = raw.replace(b"\r\n", b"\n")
        reg.update(path.relative_to(ROOT).as_posix().encode()+b"\0"+sha256(raw).digest())
    for path in source_files():
        bind(path)
    file = OUT/"p07_manifest.csv"
    for path in (file, DATA/"confirm_inputs.mat", DATA/"confirm_cal.npz", DATA/"confirm_ids.npz",
                 DATA/"confirm_probes.mat", OUT/"p07_probe_manifest.csv", OUT/"p07_training.csv",
                 OUT/"p07_predictions.csv", OUT/"p07_draws.csv"):
        bind(path)
    previous = {(r["policy"],r["model"],int(r["seed"])):r for r in csv_rows(OUT/"p07_predictions.csv")}
    train = {(r["model"],int(r["seed"])):r for r in csv_rows(OUT/"p07_training.csv")}
    require(len(previous)==58 and len(train)==21,"source receipts")
    rows = csv_rows(file)
    names, idx = layout(rows)
    raw = loadmat(DATA/"confirm_inputs.mat", variable_names=["past","stress","ref"])
    for key, shape in [("past",(200,8,N)), ("stress",(200,8,N)), ("ref",(200,N))]:
        value = raw[key]
        require(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(),key)
        field = "reference_sha256" if key=="ref" else key+"_sha256"
        require(all(digest(value[...,i],"<f4","F") == r[field] for i,r in enumerate(rows)),key+" hash")
    ref = raw["ref"].T.astype(float)
    require(np.all(ref[idx.reshape(64,16)] == ref[idx.reshape(64,16)[:,:1]]), "parent reference")
    expected = {"zero":np.full((2,N),-1,int)}
    with np.load(DATA/"confirm_cal.npz", allow_pickle=False) as data, np.load(DATA/"confirm_ids.npz") as lock:
        for p in POLICIES[1:]:
            ids = data[p+"_ids"]
            require(np.array_equal(ids,lock[p]) and data[p].shape == (2,256,6), "calibration lock")
            require(ids.shape == (2,256) and ids.dtype.kind in "iu" and
                    np.all((0<=ids)&(ids<4)) and np.isfinite(data[p]).all(), "calibration "+p)
            expected[p] = np.repeat(ids,4,axis=1)
    checks = []
    for p, m in PANEL:
        for seed in ((0,) if m.startswith("wide") else SEEDS):
            path = DATA/"pred"/f"{p}_{m}_{seed}.npz"
            bind(path)
            with np.load(path, allow_pickle=False) as data:
                q, choice, estimate, probe = (data[k] for k in ("qhat","choice","estimate","probe"))
                z = data["z"]
            original = previous[p,m,seed]
            require(digest(q,"<f4")==original["qhat_sha"] and digest(choice,"<i8")==original["choice_sha"]
                    and digest(z,"<f4")==original["latent_sha"],"frozen model drift")
            if seed:
                require(train[m,seed]["weights_sha"]==original["weight_sha"],"weight mismatch")
            command_hash = validate_prediction(q,choice,estimate,probe,expected[p],ref)
            checks.append(dict(policy=p,model=m,seed=seed,decisions=choice.size,invalid=0,
                               qhat_sha=digest(q,"<f4"),choice_sha=digest(choice,"<i8"),
                               estimate_sha=digest(estimate,"<f8"),probe_sha=digest(probe,"<i8"),
                               inferred_update_sha=command_hash))
    require(len(checks)==58, "incomplete panel")
    return reg.hexdigest(), names, idx, ref, rows, checks


def check_truth(q, commands, ref):
    require(np.array_equal(q[:,0,0],q[:,1,0]) and np.all(q[...,0]==q[:,0:1,0:1,0]), "label clocks")
    hold = np.arange(200)//17*17
    require(np.array_equal(commands,commands[...,hold]), "command hold")
    require(np.array_equal(commands[:,0,0],ref[:,hold]), "zero gain")
    # The cut position is not exported. Infer it from one nonzero first request,
    # then cross-check the other nine and all later requests against q(t).
    cut = ref[:,0] - (commands[:,0,-1,0]-ref[:,0])/(GAINS[-1]*1.075)
    rebuilt = issued(q,ref,cut)
    np.testing.assert_allclose(rebuilt,commands[...,::17],rtol=0,atol=2e-6)


def load_truth(rows, ref):
    data = loadmat(DATA/"confirm_labels.mat",variable_names=["q","plan"])
    for field, dtype in (("q","<f4"),("plan","<f8")):
        x = data[field]
        require(x.shape==(200,N,2,5) and x.dtype == np.dtype(dtype) and np.isfinite(x).all(), field)
        require(all(digest(x[:,i],dtype,"F")==r[field+"_sha256"] for i,r in enumerate(rows)),field+" hash")
    q = data["q"].transpose(1,2,3,0).astype(float)
    check_truth(q,data["plan"].transpose(1,2,3,0),ref)
    friction = np.array([float(r["friction_scale"]) for r in rows])
    require(np.isfinite(friction).all(),"friction")
    return q, friction


def metrics(pred, choice, estimate, ref, y, friction):
    cost = 1000*rms(y-ref[:,None,None])
    modeled = 1000*rms(pred-ref[:,None,None])
    diff = modeled-cost
    error = 1000*rms(pred-y)
    centered = rms(diff-diff.mean(-1,keepdims=True))
    chosen = lambda a: np.take_along_axis(a,choice[...,None],axis=-1)[...,0]
    actual, best = chosen(cost), cost.min(-1)
    fixed, zero = cost[...,4], cost[...,0]
    values = dict(regret=actual-best,tracking=actual,oracle=best,fixed=fixed,zero_gain=zero,
                  benefit_fixed=fixed-actual,benefit_zero=zero-actual,worse_fixed=actual>fixed+TOL,
                  worse_zero=actual>zero+TOL,miss=actual>best+TOL,q_chosen=chosen(error),
                  q_all=error.mean(-1),cost_mae=np.abs(diff).mean(-1),centered=centered,
                  pair_gap=centered*np.sqrt(2.5),
                  friction_mae=np.broadcast_to(abs(estimate[:,6]-friction)[:,None],actual.shape))
    return np.stack([values[k] for k in FIELDS],axis=-1), cost, modeled, error


def parent_bounds(x, weights):
    return np.quantile(weights@x,[.025,.975],axis=0)


def summarize(names, idx, ref, rows, checks, y, friction, synthetic=False):
    draws = np.random.default_rng(70716).integers(64,size=(2000,64))
    weights = np.stack([np.bincount(d,minlength=64) for d in draws])/64.
    outputs = {k:[] for k in ("","_runs","_gains","_parents","_comparisons","_failures")}
    pooled = {}
    groups = {"novel":idx[:,2:], "seen":idx[:,:2], "all":idx}
    for policy, model in PANEL:
        sample = {v:[] for v in VIEWS}
        for row in checks:
            if (row["policy"],row["model"]) != (policy,model):
                continue
            seed = row["seed"]
            if synthetic:
                q = np.broadcast_to(y[:,:,::-1] if model=="wide2" else y,(2,*y.shape))
                choice = rms(q-ref[None,:,None,None]).argmin(-1)
                est = np.zeros((2,len(y),8))
            else:
                with np.load(DATA/"pred"/f"{policy}_{model}_{seed}.npz",allow_pickle=False) as data:
                    q,choice,est = data["qhat"], data["choice"], data["estimate"]
                require(digest(q,"<f4")==row["qhat_sha"] and digest(choice,"<i8")==row["choice_sha"]
                        and digest(est,"<f8")==row["estimate_sha"], "changed after preflight")
            for v,view in enumerate(VIEWS):
                z, cost, modeled, err = metrics(q[v].astype(float),choice[v],est[v],ref,y,friction)
                require(np.isfinite(z).all(),"invalid metric")
                sample[view].append((seed,z))
                for group, cells in groups.items():
                    ix = cells.ravel()
                    for u, ctrl in enumerate(CTRL):
                        key = dict(policy=policy,model=model,seed=seed,view=view,group=group,
                                   controller=ctrl,histories=len(ix))
                        regret = z[ix,u,0]
                        worst = ix[regret.argmax()]
                        outputs["_failures"].append(dict(**key,invalid=0,feasibility="unassessed",
                            misses=int((regret>TOL).sum()),worse_fixed=int((z[ix,u,FIELDS.index("worse_fixed")]).sum()),
                            worst_trace=rows[worst]["trace_id"],regret=regret.max(),
                            worst_choice=GAINS[choice[v,worst,u]],best_gain=GAINS[cost[worst,u].argmin()]))
                        for j,gain in enumerate(GAINS):
                            true = cost[ix,u,j]
                            outputs["_gains"].append(dict(**key,gain=gain,
                                picked=int((choice[v,ix,u]==j).sum()),oracle_count=int((cost[ix,u].argmin(-1)==j).sum()),
                                tracking=true.mean(),predicted=modeled[ix,u,j].mean(),
                                cost_mae=abs(modeled[ix,u,j]-true).mean(),q_rmse=err[ix,u,j].mean(),
                                regret=(true-cost[ix,u].min(-1)).mean(),worst_tracking=true.max()))
        for view, runs in sample.items():
            for group, cells in groups.items():
                ix = cells.reshape(PARENTS,-1)
                for u, ctrl in enumerate((*CTRL,"equal")):
                    key = dict(policy=policy,model=model,view=view,group=group,controller=ctrl,
                               parents=PARENTS,histories=ix.size)
                    blocks, tails, peaks = [], [], []
                    for seed,z in runs:
                        # For equal weighting combine the two controllers after each separate choice.
                        block = z[ix].mean(2) if ctrl=="equal" else z[ix,u,:]
                        blocks.append(block.mean(1))
                        tail = np.sort(block.reshape(-1,len(FIELDS)),axis=0)[int(np.ceil(ix.size*.95))-1]
                        peak = block.max((0,1))
                        tails.append(tail)
                        peaks.append(peak)
                        run = dict(**key, seed=seed, **dict(zip(FIELDS,block.mean((0,1)))))
                        for j, metric in enumerate(PRIMARY):
                            run[metric+"_p95"] = tail[j]
                            run[metric+"_worst"] = peak[j]
                        outputs["_runs"].append(run)
                    means = np.mean(blocks,0)
                    pooled[policy,model,view,group,ctrl] = means
                    lo,hi = parent_bounds(means[:,:len(PRIMARY)],weights)
                    summary = dict(**key,seeds=len(runs),**dict(zip(FIELDS,means.mean(0))))
                    for j,metric in enumerate(PRIMARY):
                        summary[metric+"_lo"],summary[metric+"_hi"] = lo[j],hi[j]
                        summary[metric+"_p95"] = np.mean(tails,0)[j]
                        summary[metric+"_worst"] = np.max(peaks,0)[j]
                    outputs[""].append(summary)
                    if group!="all":
                        for name, nums in zip(names,means):
                            outputs["_parents"].append(dict(**key,parent_id=name,**dict(zip(PRIMARY,nums))))
    for left,right in COMPARE:
        for view in VIEWS:
            for group in groups:
                for ctrl in (*CTRL,"equal"):
                    a = pooled[left+(view,group,ctrl)][:,:len(PRIMARY)]
                    b = pooled[right+(view,group,ctrl)][:,:len(PRIMARY)]
                    d = a-b
                    lo,hi = parent_bounds(d, weights)
                    for j,field in enumerate(PRIMARY):
                        outputs["_comparisons"].append(dict(view=view,group=group,controller=ctrl,
                            policy=left[0],model=left[1],ref_policy=right[0],reference=right[1],metric=field,
                            result=a[:,j].mean(),baseline=b[:,j].mean(),delta=d[:,j].mean(),
                            lo=lo[j],hi=hi[j],better=int((d[:,j]<-1e-9).sum()),
                            worse=int((d[:,j]>1e-9).sum()),parents=PARENTS))
    return outputs


def self_test():
    # Purely synthetic clocks and gains. No production arrays or outcomes are opened.
    rng = np.random.default_rng(704)
    n = 8
    ref = rng.normal(size=(n,200))*.05
    cut = rng.normal(size=n)*.1
    q = rng.normal(size=(n,2,5,200)).astype("f")*.1
    q[:,1,0] = q[:,0,0]
    q[...,0] = q[:,0:1,0:1,0]
    plan = np.empty(q.shape)
    for i in range(n):
        for c in range(2):
            for b,k in enumerate(GAINS):
                accum = prev = 0.
                for t in range(0,200,17):
                    e = ref[i,t]-(q[i,c,b,t-1] if t else cut[i])
                    accum += e
                    correction = e+.075*accum if c == 0 else e+.55*(e-prev)
                    plan[i,c,b,t:t+17] = ref[i,t]+k*correction
                    prev = e
    check_truth(q,plan,ref)
    estimate = np.zeros((n,8))
    estimate[:,0] = cut
    choice = rms(q-ref[:,None,None]).argmin(-1)
    probe = np.full((2,n),-1,dtype=int)
    args = [np.stack([a,a]) for a in (q,choice,estimate)]
    validate_prediction(*args,probe,probe,ref)
    wrong = (choice+1)%5
    try:
        validate_prediction(args[0],np.stack([wrong,wrong]),args[2],probe,probe,ref)
    except ValueError as err:
        require(str(err)=="wrong gain choice","negative test")
    else:
        raise RuntimeError("corrupted choice accepted")
    for selected in (choice,wrong):
        z, cost, _, _ = metrics(q.astype(float),selected,estimate,ref,q.astype(float),np.zeros(n))
        require(np.all(z[...,1:5]==0),"perfect forecast")
        require(np.all(z[...,0]>=0),"negative regret")
        np.testing.assert_allclose(z[...,0],z[...,FIELDS.index("tracking")]-cost.min(-1))
    require(len(PANEL)==24 and len(COMPARE)==34, "panel design")
    identity = [dict(trace_id=str(i)) for i in range(N)]
    coords = np.arange(N).reshape(PARENTS,4,2,2)
    responses = np.broadcast_to(np.arange(5)[None,None,:,None]*.001,(N,2,5,200))
    models = [dict(policy=p,model=m,seed=0) for p,m in PANEL]
    results = summarize(range(PARENTS),coords,np.zeros((N,200)),identity,models,
                        responses,np.zeros(N),synthetic=True)
    case = next(r for r in results["_comparisons"] if r["metric"]=="regret")
    np.testing.assert_allclose([case[k] for k in ("delta","lo","hi")],[-4.]*3)
    require(len(results[""]) == 432 and len(results["_comparisons"]) == 4284,"table sizes")
    print("Synthetic clock, choice corruption, perfect forecast and panel checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test",action="store_true")
    action.add_argument("--check-inputs",action="store_true")
    action.add_argument("--score",action="store_true")
    parser.add_argument("--expect")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.score:
        require(STAMP.is_file() and args.expect == STAMP.read_text().strip(), "preflight receipt missing or wrong")
    value,names,idx,ref,rows,checks = preflight()
    print("P07 panel",value,flush=True)
    if args.check_inputs:
        write("_checks",checks)
        STAMP.write_text(value+"\n")
        return
    require(value == args.expect, "panel, source or inputs changed after preflight")
    outputs = summarize(names,idx,ref,rows,checks,*load_truth(rows,ref))
    for tag, data in outputs.items():
        write(tag,data)
        print("p07_score"+tag,len(data))


if __name__ == "__main__":
    main()
