"""P11F. Execute the anchor for 85 ms, then rebranch for 115 ms in simulation."""
import numpy as np

from p11_family import WORK, load, simulate, digest
from p11_tasks import table
from p11_decide import group, interval, hash_arrays, rms, IDX, N

CUT = 85
METHODS = ("none","extra_compute","state","weights","both","common","RLS","bounded_RLS")


def run_anchor(hidden, visible):
    """A simulator boundary. Only delivered rotor and current packets cross it."""
    u = visible["plan"][:,:1,:CUT]
    _,s,r = simulate(hidden["cut"],hidden["params"],u,trace=True)
    h = r[:,0]
    q = visible["rx"][:,-1,6]
    trust = visible["rx"][:,-1,7]
    g = np.random.default_rng(111220)
    source = np.maximum.accumulate(np.arange(CUT)-g.integers(1,4,(len(s),CUT)),1)
    unique = (source>=0)&(np.diff(source,axis=1,prepend=-10)>0)
    keep = unique & (g.random(unique.shape)>.05)
    step = np.stack([q,q*100],1)[:,None,:]
    val = np.round(h[:,:,:2]/step+g.normal(0,.15,(len(h),CUT,2)))*step
    delivered = val[IDX[:,None],source.clip(0)]
    aligned = np.where(trust[:,None],source,np.arange(CUT)-2)
    keep &= (aligned>=0)
    assert keep.any(1).all() and (aligned<=np.arange(CUT)).all()
    return s[:,0], (aligned,keep,np.where(keep[:,:,None],delivered,0.))


def targets(hidden, state, visible):
    y = simulate(state,hidden["params"],visible["plan"][:,:,CUT:],visible["gain"])[0]
    np.testing.assert_array_equal(y[:,0],hidden["labels"][:,0,CUT:])
    # Changing the plan starts at the second decision, not at the original fork.
    assert CUT%17==0 and (y[:,:,0]==y[:,:1,0]).all()
    return 1000*y


def features(x):
    return np.stack([np.ones(x.shape[:-1]), x[...,1]*.25,
                     x[...,5]*.1, np.tanh(x[...,5]*4)],-1)


def regress(x, residual, valid):
    # A shared four-parameter mapping from observable predicted motion to
    # current rotor discrepancy. Forget only on delivery of a distinct packet.
    w = np.zeros((len(x),4))
    P = np.tile(2.*np.eye(4),(len(x),1,1))
    for k in range(CUT):
        v = x[:,k]
        tmp = (P@v[:,:,None])[:,:,0]
        gain = tmp/(.985+(tmp*v).sum(1))[:,None]
        err = residual[:,k]-(v*w).sum(1)
        ok = valid[:,k]
        w[ok] += gain[ok]*err[ok,None]
        P[ok] = (P[ok]-gain[ok,:,None]*tmp[ok,None,:])/.985
    return w


def project(state, params, scores, u, plan, gain, packets):
    n = len(u)
    rep = lambda v: np.repeat(v,4,axis=0)
    flat = lambda x: x.reshape(n*4,-1)
    p,s = flat(params),flat(state)
    pre, cut, trace = simulate(s,p,rep(u),trace=True)
    trac = trace[:,0]
    c = cut[:,0]
    commands,g = rep(plan),rep(gain)
    base,_,future = simulate(c,p,commands,g,True)
    extra = simulate(c,p,commands,g)[0]
    assert np.array_equal(extra,base)
    stamp, ok, delivered = map(rep,packets)
    valid = ok[...,None]
    x = trac[np.arange(len(trac))[:,None],stamp.clip(0)]
    err = np.where(valid,delivered-x[...,:2],0.)
    count = ok.sum(1)
    assert np.isfinite(err).all() and count.min()>4
    # Mean innovation over the last 12 received slots. Velocity comes from a
    # bounded slope of the past residual, not from the future simulated target.
    idx = np.where(ok,np.arange(CUT),-1).max(1)
    sel = ok & (np.arange(CUT)>idx[:,None]-12)
    mass = sel.sum(1).clip(1)
    mean = (sel[:,:,None]*err).sum(1)/mass[:,None]
    rel = stamp-(sel*stamp).sum(1)[:,None]/mass[:,None]
    slope = (sel*rel*err[...,0]).sum(1)/(1+(sel*rel**2).sum(1))
    corr = np.clip(mean[:,0],-.03,.03)
    updated = c.copy()
    updated[:,0] += corr
    updated[:,2] += corr
    updated[:,[1,3]] += np.clip(1000*slope,-1,1)[:,None]
    updated[:,4] += np.clip(mean[:,1],-1,1)
    updated[:,15] += corr
    revised = simulate(updated,p,commands,g)[0]
    # State-only and weight-only results are reported separately.
    past = 1/(1+10*scores)
    e = np.sqrt(1+(err/[.0006,.08])**2)-1
    new_score = (e.sum((1,2))/(2*count)).reshape(n,4)
    post = past/(1+new_score)**2
    phi = features(future)
    beta = regress(features(x),err[:,:,0],ok)
    curve = np.einsum("bjtf,bf->bjt",phi,beta)
    def blend(y,w):
        return 1000*np.einsum("bm,bmjt->bjt",w/w.sum(1,keepdims=True),y.reshape(n,4,7,-1))
    results = dict(none=blend(base,past),extra_compute=blend(extra,past),
                   state=blend(revised,past),weights=blend(base,post),both=blend(revised,post),
                   common=blend(base+corr[:,None,None],past),
                   RLS=blend(base+curve,past),
                   bounded_RLS=blend(base+.015*np.tanh(curve/.015),post))
    np.testing.assert_array_equal(results["extra_compute"],results["none"])
    return results


def main():
    visible = load("validation")
    hidden = load("validation",True)
    tape = WORK/"validation_physics.npz"
    before = digest(tape)
    with np.load(tape) as f:
        state,params,scores = f["state"].astype(float),f["parameters"].astype(float),f["score"][:,:4]
        orig = hash_arrays(f["base"])
    cut,packets = run_anchor(hidden,visible)
    inputs = (state,params,scores,visible["plan"][:,:1,:CUT],visible["plan"][:,:,CUT:],visible["gain"])
    pred = project(*inputs,packets)
    # Poison unavailable measurements. No counterfactual target crosses project().
    stamp,ok,z = packets
    poison = np.where(ok[:,:,None],z,np.nan)
    check = project(*(x[:8] for x in inputs),(stamp[:8],ok[:8],poison[:8]))
    for k in METHODS:
        np.testing.assert_allclose(pred[k][:8],check[k],atol=1e-10)
    assert before==digest(tape)
    hashes = {k:hash_arrays(pred[k]) for k in METHODS}
    truth = targets(hidden,cut,visible)
    ref = 1000*visible["ref"][:,None,CUT:]
    j = rms(truth-ref)
    rows,parents = [],[]
    metrics = {}
    for method,y in pred.items():
        errors = y-truth
        pick = rms(y-ref).argmin(1)
        track = j[IDX,pick]
        metrics[method] = dict(position=rms(errors).mean(1),
              effect=rms(errors[:,1:]-errors[:,:1]).mean(1),tracking=track,
              regret=track-j.min(1),wrong=(track>j.min(1)+1e-8).astype(float))
        for metric,vals in metrics[method].items():
            delta = group(vals-metrics["none"][metric])
            lo,hi = interval(delta)
            rows.append(dict(method=method,metric=metric,unit="fraction" if metric=="wrong" else "mrad",
                parents=N,histories=len(y),branches=y.shape[0]*y.shape[1],received=ok.sum(),
                forecast_ms=115,mean=vals.mean(),p95=np.quantile(vals,.95),
                delta_vs_none=delta.mean(),lo=lo,hi=hi,improved=(delta< -1e-8).sum(),
                worsened=(delta>1e-8).sum(),first_sha=orig,forecast_sha=hashes[method]))
        print(method,*(round(v.mean(),6) for v in metrics[method].values()))
    for i in range(N):
        parents.append(dict(parent=512+i,task=i%4+1,**{m+"_"+k:group(v)[i] for m in METHODS
                            for k,v in metrics[m].items() if k in ("position","effect","regret")}))
    table("feedback",rows)
    table("feedback_parents",parents)


if __name__=="__main__":
    main()
