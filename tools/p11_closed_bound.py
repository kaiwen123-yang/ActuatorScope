"""Local error propagation diagnostic on identical T1 outer controllers. Simulation only."""
import numpy as np

from p11_family import load, WORK, simulate, rms
from p11_physics import select, refine, history
from p11_tasks import table

UNITS = np.array([.1,5,.1,5,4,1,.1,10,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1,.1])


def transition(s,p,u,g,k):
    # The branch scheduler and its held reference belong to the augmented state.
    if k%17:
        u = np.where(g!=0,s[:,16],u)
        g = np.zeros_like(g)
    _,step,tr = simulate(s,p,u[:,None,None],g[:,None],True)
    return step[:,0],np.abs(tr[:,0,0,3])>tr[:,0,0,4]


def jacobian(s,p,u,g,k,eps):
    n = len(s)
    offsets = eps*UNITS*np.eye(19)
    def shift(sign):
        z = (s[:,None]+sign*offsets).reshape(n*19,19)
        raw = transition(z,np.repeat(p,19,0),np.repeat(u,19),np.repeat(g,19),k)[0]
        return raw.reshape(n,19,19)/UNITS
    return ((shift(1)-shift(-1))/(2*eps)).transpose(0,2,1)


def length(x):
    return np.sqrt((x*x).sum(-1))


def run(rounded=False):
    d = load("validation",True)
    mask = d["parent"]%4==0
    assert len(np.unique(d["parent"][mask]))==32
    replicate = lambda x: np.repeat(x[mask],7,0)
    x = replicate(d["cut"])
    p = replicate(d["params"])
    with np.load(WORK/"validation_physics.npz") as f:
        theta = replicate(f["parameters"][:,0]).astype(float)
        est = replicate(f["state"][:,0]).astype(float)
        cached = f["G0"][mask].reshape(-1,200)
    if not rounded:
        rx = d["rx"][mask]
        exact_p = refine(rx,select(rx,"known"))
        exact_x = history(rx,exact_p)[0]
        np.testing.assert_array_equal(exact_p.astype("f"),theta[::7])
        np.testing.assert_array_equal(exact_x.astype("f"),est[::7])
        theta,est = [np.repeat(a,7,0) for a in (exact_p,exact_x)]
    g = d["gain"][mask].ravel()
    plan = d["plan"][mask].reshape(-1,200)
    reference = d["labels"][mask].reshape(-1,200)
    log_b = np.log(np.maximum(length((est-x)/UNITS),1e-300))
    series = []
    recomputed = []
    # Cache stores rounded initial estimates. Replay from these states and check
    # the original unrounded model separately; never correct estimates with truth.
    for k,u in enumerate(plan.T):
        jac = jacobian(est,theta,u,g,k,1e-6)
        if k in (0,17,85,199):
            other = jacobian(est[:32],theta[:32],u[:32],g[:32],k,5e-7)
            # Retain slope differences including at discontinuities.
            print("slope check",k,float(np.max(abs(other-jac[:32]))),flush=True)
        L = np.linalg.svd(jac,compute_uv=False)[:,0]
        nxt,actual_clipped = transition(x,p,u,g,k)
        same,estimated_at_true = transition(x,theta,u,g,k)
        pred,estimated_clipped = transition(est,theta,u,g,k)
        np.testing.assert_allclose(nxt[:,2],reference[:,k],atol=5e-13,rtol=1e-10)
        eps = length((nxt-same)/UNITS)
        delta = (est-x)/UNITS
        exact = length((pred-nxt)/UNITS)
        local = L*length(delta)+eps
        dynamics = (pred-same)/UNITS
        linear = np.einsum("bij,bj->bi",jac,delta)
        miss = length(dynamics-linear)
        mismatch = estimated_at_true!=estimated_clipped
        log_b = np.logaddexp(log_b+np.log(L),np.log(np.maximum(eps,1e-300)))
        series.append(np.stack([L,eps,exact,local,miss,mismatch,actual_clipped!=estimated_clipped,
                     abs(pred[:,2]-nxt[:,2])*1000, log_b/np.log(10),length(dynamics),
                     L*length(delta)],-1))
        recomputed.append(pred[:,2])
        x,est = nxt,pred
    observed = np.stack(recomputed,1)
    if not rounded:
        np.testing.assert_array_equal(observed.astype("f"),cached)
    target = d["ref"][mask,None]
    choose = lambda a:rms(a.reshape(-1,7,200)-target).argmin(1)
    pick,original = choose(observed),choose(cached)
    print("changes vs cached",int((pick!=original).sum()),flush=True)
    stats = np.stack(series,1)
    assert np.isfinite(stats).all()
    rows = []
    for gain in np.unique(g):
        values = stats[g==gain]
        for name,choose in (("all",np.ones(values.shape[:2],bool)),
                   ("common_mode",values[:,:,5]==0),("cross_clip",values[:,:,5]>0)):
            block = values[choose]
            if not len(block):
                continue
            L,eps,exact,local,miss,flip,disagree,dq,logbound,dy,slope = block.T
            tail = values[:,-1,8]
            rows.append(dict(gain=gain,group=name,source_parents=32,histories=256,
                   updates=len(block),local_L_median=np.median(L),L_p95=np.percentile(L,95),
                   local_defect_mean=eps.mean(),state_error_mean=exact.mean(),linearization_miss_mean=miss.mean(),
                   p95_miss=np.quantile(miss,.95),dynamics_above_slope=int((dy>slope+1e-8).sum()),
                   above_L_times_actual_plus_eps=int((exact>local+1e-8).sum()),
                   different_clip_paths=int(disagree.sum()),q_rms_mrad=np.sqrt(np.mean(dq*dq)),
                   final_log10_bound_median=np.median(tail) if name=="all" else "NA",
                   stacked_above_bound=int((np.log10(exact+1e-300)>logbound+1e-8).sum()),
                   q_cache_difference_max_mrad=1000*abs(observed[g==gain]-cached[g==gain]).max()))
    table("closed_bound"+("_rounded" if rounded else ""),rows)
    print("verified",len(x)*200,"state updates",len(rows),"strata",flush=True)


if __name__=="__main__":
    run(rounded=True)
    run()
