"""Offline calibration on 22122001 only. Label-free generation of forecasts on 24122001."""
import argparse
import json
from pathlib import Path
import numpy as np

from p19_bench import digest, store_json
from p21_headroom import effects, oracle
from p24_generate import VIEWS, CAL, NEW
from p24_infer import KINDS, SEEDS, verify_source, models
import p24_infer as infer

N = 256
HERE = Path(__file__).resolve().parent
DIRECTIONS = ("constant","context","tail")
EXTRA = ("fir_global","fir_context","fir_tail")
METHODS = ("grid",*KINDS,*DIRECTIONS,*EXTRA)
METRICS = ("dq_mrad","q_mrad","regret_mrad","gain")
PRIVILEGED = ("best_segment","best_vertex","best_hull","no_step","full_step","norm","gain")


def rms(x):
    return np.sqrt(np.mean(x*x,axis=(-2,-1)))


def moments(c,err):
    # For each sample, calculate sufficient statistics of the action-effect loss
    # ||err + a[0]*c[0]+...||^2, not the absolute-position loss.
    d = c.reshape(len(c),c.shape[1],-1)
    y = err.reshape(len(c),-1,1)
    return d@d.transpose(0,2,1)/d.shape[2], -(d@y)[:,:,0]/d.shape[2]


def fit(x,gram,rhs):
    mean, scale = x.mean(0), x.std(0).clip(1e-6)
    design = np.column_stack([np.ones(len(x)),(x-mean)/scale])
    f = design.shape[1]
    d = gram.shape[1]
    lhs = np.einsum("nij,nk,nl->ikjl",gram,design,design,optimize=True).reshape(d*f,d*f)
    reg = .05*gram.diagonal(axis1=1,axis2=2).sum(0)
    penalty = np.repeat(reg,f)
    penalty[::f] = 0
    target = (rhs.T@design).ravel()
    beta = np.linalg.lstsq(lhs+np.diag(penalty),target,rcond=1e-12)[0]
    return [v.tolist() for v in (mean,scale,beta.reshape(d,f))]


def apply(model,x):
    mean,scale,beta = [np.array(v) for v in model]
    return np.column_stack([np.ones(len(x)),(x-mean)/scale])@beta.T


def predictors(a):
    # None of these values use reference tracking, target labels or task identity.
    grid = a["grid"]
    delta = effects(grid)
    w = a["weights"]
    spread = np.sqrt(np.sum(w*rms(effects(a["world"])-delta[:,None])**2,axis=1))
    info = np.log1p(a["info"].mean(-1))
    strength = info/(1+info)
    base = np.column_stack([np.log1p(rms(delta)),np.log1p(spread),
                            -(w*np.log(w.clip(1e-30))).sum(1),strength])
    error = np.log1p(a["errors"])
    # The 200-slot observer worlds are not aligned with the 240-slot worlds.
    # Use permutation-invariant summaries, never pair their indices.
    tail = np.column_stack([operation(z,axis=1) for z in (error[:,1],error[:,1]-error[:,0])
                            for operation in (np.min,np.mean,np.std)])
    taps = [delta]
    for k in (5,15,30):
        delayed = np.zeros_like(delta)
        delayed[:,:,k:] = delta[:,:,:-k]
        taps.append(delta-delayed)
    yield None, np.stack(taps,axis=1), [np.empty((len(grid),0)),base,np.column_stack([base,tail])]
    for seed in SEEDS:
        c = a[f"full_{seed}"] - grid
        ctx = np.column_stack([base,np.log1p(rms(effects(c)))])
        yield seed,c[:,None],[np.empty((len(grid),0)),ctx,np.column_stack([ctx,tail])]


def calibrate(data,truth):
    err = effects(data["grid"]-truth)
    fits = {}
    for seed,motions,features in predictors(data):
        gram,rhs = moments(motions if seed is None else effects(motions),err)
        fits[str(seed)] = [fit(x,gram,rhs) for x in features]
    return fits


def forecasts(a, fits):
    grid = a["grid"]
    yield "grid",grid,np.zeros(len(grid))
    for k in KINDS:
        for seed in SEEDS:
            yield k,a[f"{k}_{seed}"],np.ones(len(grid))
    for seed,motions,features in predictors(a):
        for j,x in enumerate(features):
            coeff = apply(fits[str(seed)][j],x)
            if seed is None:
                # One causal FIR for all six action contrasts, no anchor change.
                y = grid.copy()
                y[:,1:] += np.einsum("ni,nijt->njt",coeff,motions)
                yield EXTRA[j],y,np.linalg.norm(coeff,axis=1)
            else:
                alpha = coeff[:,0].clip(0.,1.)
                yield DIRECTIONS[j],grid+alpha[:,None,None]*motions[:,0],alpha


def make_decisions(a,fits,ref):
    # Keep decision generation separate from any reading of new labels.
    outputs = {}
    for name,y,gain in forecasts(a,fits):
        pick = np.argmin(rms((y-ref[:,None,:])[:,:,None,:]),axis=1)
        outputs.setdefault(name,[]).append((y,pick,gain))
    assert set(outputs)==set(METHODS)
    return {k:outputs[k] for k in METHODS}


def diagnose(a,y):
    """Privileged, post-decision only. No path to calibration."""
    err = effects(a["grid"]-y)
    upper = []
    for seed in SEEDS:
        c = effects(a[f"full_{seed}"]-a["grid"])
        h,b = moments(c[:,None],err)
        opt = np.divide(b[:,0],h[:,0,0],out=np.zeros(len(y)),where=h[:,0,0]>0).clip(0,1)
        loss = rms(err+c*opt[:,None,None])
        assert np.all(loss<=np.minimum(rms(err),rms(err+c))+1e-7)
        upper.append(np.column_stack([loss,opt==0,opt==1,rms(c),opt]))
    upper = np.mean(upper,axis=0)
    w = effects(a["world"])
    target = effects(y)
    best,_ = oracle(w,target)
    vertex = rms(w-target[:,None]).min(1)
    assert np.all(best<=vertex+1e-5) and np.all(best<=rms(err)+.001)
    return np.column_stack([upper[:,0],vertex,best,upper[:,1:]])


def read(work,seed,view,which,hashes,sources):
    arrays = {}
    refs = []
    for i in which:
        path = work/"features"/f"{seed}_{i:04}.npz"
        pred = work/"pred"/path.name
        prior = sources.get(path.name)
        if prior is None:
            sig = dict(source=verify_source(path,seed,i),script=digest(Path(infer.__file__)),weights=hashes)
            rec = json.loads(pred.with_suffix(".json").read_text())
            assert rec==dict(sig=sig,sha=digest(pred))
            sources[path.name] = [sig["source"],rec["sha"]]
        with np.load(path,allow_pickle=False) as f, np.load(pred,allow_pickle=False) as g:
            for k in ("world","info","weights","errors"):
                v = f[view+"_"+k]
                if k=="world":
                    v = v[...,0].astype(float)*1000
                arrays.setdefault(k,[]).append(v.astype(float,copy=False))
            for k in ("grid",*[f"{kind}_{s}" for kind in KINDS for s in SEEDS]):
                arrays.setdefault(k,[]).append(1000*g[view+"_"+k].astype(float))
            refs.append(1000*f["ref"])
    return {k:np.concatenate(v) for k,v in arrays.items()}, np.concatenate(refs)


def labels(work,seed,which):
    y,score = [],[]
    for i in which:
        with np.load(work/"features"/f"{seed}_{i:04}.npz",allow_pickle=False) as f:
            y.append(f["y"][...,0].astype(float)*1000)
            score.append(f["score"])
    return np.concatenate(y),np.concatenate(score)


def check_old(root,view,cal,truth):
    if view=="coarse50":
        return
    with np.load(root/"p22/scored/p22_stats.npz",allow_pickle=False) as z:
        names = z["names"].tolist()
        for k in ("grid",*[f"{kind}_{s}" for kind in KINDS for s in SEEDS]):
            v = rms(effects(cal[k]-truth))
            np.testing.assert_allclose(v,z[view][names.index(k),:len(v),3],rtol=1e-4,atol=.001)


def evaluate(root,work,view,which,hashes,sources):
    cal,_ = read(work,CAL,view,which,hashes,sources)
    truth,_ = labels(work,CAL,which)
    check_old(root,view,cal,truth)
    fits = calibrate(cal,truth)
    del cal,truth
    panels,raw,head = [],[],[]
    for i in which:
        a,r = read(work,NEW,view,[i],hashes,sources)
        outputs = make_decisions(a,fits,r)
        y,score = labels(work,NEW,[i])
        observed = {}
        for name,models_ in outputs.items():
            rows = []
            for estimate,pick,scale in models_:
                error = estimate-y
                regret = score[np.arange(len(y)),pick]-score.min(1)
                rows.append(np.column_stack([rms(effects(error)),rms(error),regret,scale]))
            observed[name] = np.stack(rows)
        panels.append(np.stack([v.mean(0) for v in observed.values()]))
        raw.append(np.stack([observed[k][:,:,0] for k in (*KINDS,*DIRECTIONS)]))
        head.append(diagnose(a,y))
    panel,raw,head = np.concatenate(panels,axis=1),np.concatenate(raw,axis=2),np.concatenate(head)
    assert np.isfinite(panel).all() and np.isfinite(head).all()
    return panel,raw,head,fits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("p21",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--pilot",action="store_true",help="calibration-only plumbing and sanity tests")
    a = p.parse_args()
    _,hashes = models(a.p21)
    sources = {}
    if a.pilot:
        for view in VIEWS:
            cal,r = read(a.work,CAL,view,[0],hashes,sources)
            truth,_ = labels(a.work,CAL,[0])
            check_old(a.p21,view,cal,truth)
            fit0 = calibrate(cal,truth)
            make_decisions(cal,fit0,r)
            diagnose(cal,truth)
            print("PASS pilot, calibration only",view)
        return
    a.out.mkdir(exist_ok=False,parents=True)
    summary = dict(names=np.array(METHODS),metrics=np.array(METRICS),oracle_names=np.array(PRIVILEGED))
    fitted = {}
    for v in VIEWS:
        x,raw,head,fitted[v] = evaluate(a.p21,a.work,v,range(0,N,32),hashes,sources)
        summary[v] = x.astype("f")
        summary[v+"_seed"] = raw.astype("f")
        summary[v+"_oracle"] = head.astype("f")
        print("PASS",v,x.shape,flush=True)
    path = a.out/"p24_stats.npz"
    np.savez_compressed(path,**summary)
    store_json(a.out/"p24_fit.json",fitted)
    files = [Path(__file__),Path(infer.__file__),HERE/"p24_generate.py",HERE/"p24_prefix.cpp"]
    store_json(a.out/"p24_stats.json", dict(sha=digest(path),cal=CAL,new=NEW,hardware=False,
             models=hashes,nparents=N,fits=digest(a.out/"p24_fit.json"),sources=sources,
             code={p.name:digest(p) for p in files},folds=list(VIEWS)))


if __name__=="__main__":
    main()
