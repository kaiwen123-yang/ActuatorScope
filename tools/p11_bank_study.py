"""P11U. Full mechanism sweeps, forecast disagreement and analytic retrieval."""
import hashlib
from pathlib import Path
import time

import numpy as np

from p11_family import WORK, load, simulate, digest
from p11_fork import rms
from p11_tasks import table
from p11_physics import catalog, history, norm, refine
from p11_decide import interval, group, hash_arrays, N, IDX

COUNTS = (1,4,8,96)


def worlds(rx,plan,gain):
    params = catalog("known")
    assert len(params)==96
    n = len(rx)
    p = np.tile(params,(n,1))
    s,_,r = history(np.repeat(rx,96,0),p)
    score = norm(r).reshape(n,96)
    best = np.argsort(score,kind="stable",axis=1)
    index = np.arange(n)*96+best[:,0]
    p[index] = refine(rx,p[index])
    s[index],_,err = history(rx,p[index])
    score[np.arange(n),best[:,0]] = norm(err)
    y = simulate(s,p,np.repeat(plan,96,0),np.repeat(gain,96,0))[0]
    q = y.reshape(n,96,7,200)[np.arange(n)[:,None],best]
    return 1000*q, np.take_along_axis(score,best,axis=1)


def weighted(y,score,r,count):
    m = y[:,:count]
    w = 1/(1+10*score[:,:count])
    w /= w.sum(1,keepdims=True)
    mean = np.einsum("bm,bmjt->bjt",w,m)
    costs = rms(m-r[:,None,None])
    expected = np.einsum("bm,bmj->bj",w,costs)
    info = expected.min(1)-(w*costs.min(2)).sum(1)
    assert np.min(info)>-1e-8
    residual = m-mean[:,None]
    spread = np.sqrt((w[:,:,None]*np.square(rms(residual[:,:,1:]-residual[:,:,:1]))).sum(1)).mean(1)
    same = (costs.argmin(2)==costs.argmin(2)[:,:1]).all(1)
    return dict(y=mean,cost=expected,spread=spread,info=info,agree=same,neff=1/(w*w).sum(1),
                score=score[:,0])


def estimate(split):
    visible = load(split)
    blocks = []
    with np.load(WORK/f"{split}_physics.npz") as f:
        expected = f["base"]
    for i in range(0,len(expected),32):
        x = slice(i,i+32)
        y,score = worlds(*(visible[k][x] for k in ("rx","plan","gain")))
        np.testing.assert_array_equal((y[:,:8]/1000).astype("f"),expected[x])
        blocks.append({n:weighted(y,score,1000*visible["ref"][x],n) for n in COUNTS})
        if i%256==0:
            print(split,i,len(expected),flush=True)
    return {n:{k:np.concatenate([v[n][k] for v in blocks]) for k in blocks[0][n]} for n in COUNTS}


def sensitivity(A,B,r,mode):
    # A: prewhitened [batch,120,2,4]. B: causal output derivative [batch,7,20,4].
    # Project a bounded per-packet linear correction along each future direction.
    # Scale: a typical 10% step and a unit ridge floor in whitened coordinates.
    den = np.square(A).sum((2,3))
    d = np.einsum("bisp,bis->bip",A,-r)/(den[:,:,None]+100.)
    d = .10*np.tanh(d/.10)
    q = B.reshape(len(A),-1,4)
    h = np.roll(A,1,-1) if mode=="permuted" else A
    if mode=="uniform":
        c = np.broadcast_to((den>0)[:,None,:],(len(A),q.shape[1],120))
    else:
        c = np.einsum("bkp,bisp->bkis",q,h)
        c = np.square(c).sum(-1)/(np.square(q).sum(-1)[:,:,None]*den[:,None,:]+1e-12)
    post = np.einsum("bki,bip->bkp",c,d)/(1+c.sum(-1,keepdims=True))
    return (post*q).sum(-1).reshape(B.shape[:-1]).repeat(10,-1)


def analytic(split):
    with np.load(WORK/f"{split}_physics.npz") as f:
        A,B,r = [f[k][:,0].astype(float) for k in ("A","B","innovation")]
        y = f["G0"].astype(float)*1000
    repeat = load(split)["rx"][:,-120:,4].astype(bool)
    assert np.all(A[repeat]==0) and np.all(r[repeat]==0)
    modes = ("physical","uniform","permuted")
    shifts = {k:[] for k in modes}
    for i in range(0,len(y),32):
        z = slice(i,i+32)
        for k in modes:
            shifts[k].append(sensitivity(A[z],B[z],r[z],k))
    return {"no_correction":y,**{k:y+np.concatenate(v) for k,v in shifts.items()}}


def summarize(world,truth,ref,n):
    y = world["y"]
    J = rms(truth-ref[:,None])
    pred = rms(y-ref[:,None])
    a = pred.argmin(1)
    b = world["cost"].argmin(1)
    reg = lambda k:J[IDX,k]-J.min(1)
    effect = rms((y[:,1:]-y[:,:1])-(truth[:,1:]-truth[:,:1])).mean(1)
    score = world["score"]
    spread,info = world["spread"],world["info"]
    same = world["agree"]
    delta = group(reg(b)-reg(a))
    lo,hi = interval(delta)
    mean = lambda x:float(x.mean()) if len(x) else "NA"
    row = dict(worlds=n,parents=N,histories=N*8,effective=mean(world["neff"]),
               position_mrad=mean(rms(y-truth)),effect_mrad=mean(effect),spread_mrad=mean(spread),
               info_mrad=mean(info),trajectory_regret_mrad=mean(reg(a)),cost_regret_mrad=mean(reg(b)),
               changed=int((a!=b).sum()),cost_minus_trajectory=delta.mean(),lo=lo,hi=hi,
               unanimous=int(same.sum()),unanimous_wrong=int((same&(reg(b)>1e-8)).sum()),
               unanimous_regret_mrad=mean(reg(b)[same]),forecast_sha=hash_arrays(y,world["cost"]))
    rows = []
    for name,x in (("action_spread",spread),("information",info),("residual",score)):
        # Fractional assignment at the boundary keeps the decision count fixed.
        x = np.round(x,9)
        threshold = np.sort(x)[-256]
        top,eq = x>threshold,x==threshold
        weight = top.astype(float)+eq*(256-top.sum())/eq.sum()
        assert abs(weight.sum()-256)<1e-6
        rows.append(dict(worlds=n,criterion=name,parents=N,histories=len(x),selected=256,
                         ties=eq.sum(),cut=threshold,selected_effect=(weight@effect)/256,
                         selected_cost_regret=(weight@reg(b))/256,
                         remaining_cost_regret=(1-weight)@reg(b)/768))
    return row,rows


def main():
    before = digest(WORK/"validation_physics.npz")
    worlds_by_n = estimate("validation")
    retrieval = analytic("validation")
    # Only now read validation labels. No calibration data enters this job.
    with np.load(WORK/"validation.npz") as d:
        truth,ref = [1000*d[k] for k in ("labels","ref")]
    result, ranks, attention = [],[],[]
    for n in COUNTS:
        summary,rows = summarize(worlds_by_n[n],truth,ref,n)
        result.append(summary)
        ranks.extend(rows)
    values = {}
    j = rms(truth-ref[:,None])
    for name,y in retrieval.items():
        pick = rms(y-ref[:,None]).argmin(1)
        err = y-truth
        nums = dict(position=rms(err).mean(1),effect=rms(err[:,1:]-err[:,:1]).mean(1),
                    regret=j[IDX,pick]-j.min(1))
        values[name] = nums
        for key,x in nums.items():
            diff = group(x-values["no_correction"][key])
            lo,hi = interval(diff)
            attention.append(dict(model=name,metric=key,parents=N,histories=len(x),mean_mrad=x.mean(),
                                  delta_vs_G0_mrad=diff.mean(),lo=lo,hi=hi,
                                  changed_from_G0=(pick!=rms(retrieval["no_correction"]-ref[:,None]).argmin(1)).sum()))
    assert before==digest(WORK/"validation_physics.npz")
    table("world_bank",result)
    table("world_risk",ranks)
    table("world_physical",attention)
    print("verified",len(result),len(ranks),len(attention),flush=True)


if __name__=="__main__":
    main()
