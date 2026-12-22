"""Post-hoc diagnostics on P1D. Scores and timings do not change the P1D criterion."""
import json,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch as t
from scipy.special import logsumexp, expit
import p1_data as a,p1b_data as b,p1_net as old,p1b_net as net,p1_forward as fw,p1_score as sc,p1d as d

def summarize_timing():
    # One parent, 8 completed histories, 3 preloads, 4 references, 10 samples.
    # Warm known load/action table; queued times include host data path but no external I/O.
    old.setup(4111)
    src=d.data(d.ROOTS[0])
    bank=a.tables()[0][:,::2]
    choices=[('physical','cpu'),('gru','cpu'),('signed','cpu'),('gru','cuda'),('signed','cuda')]
    times={k+'_'+dev:[] for k,dev in choices}
    for i in range(72):
        for u in range(len(choices)):
            kind,dev=choices[(u+i)%len(choices)]
            tic=time.perf_counter_ns()
            h=fw.observed(src['context'][i:i+1],src['obs'][i:i+1])
            w,j=fw.infer(h,kind,4111,dev)
            response=np.einsum('j,jabcd->abcd',w[0].astype(float),bank[j[0]])
            elapsed=(time.perf_counter_ns()-tic)/1.e6
            assert response.shape==(3,4,10,3) and np.isfinite(response).all()
            if i>=8:times[kind+'_'+dev].append(elapsed)
    return {k:dict(n=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),
               p99=float(np.percentile(v,99)),above20=int((np.array(v)>20.).sum()))for k,v in times.items()}
def audit(root):
    obs=d.data(root)
    bank=a.tables()[0][:,::2]
    profile=obs['profile'].astype(float)
    # Extra spike-vs-constant evidence. Uses the synthetic population scale, not the hidden identity.
    # The likelihood for several context-dependent processes is only approximated here.
    ll=profile.sum(1)
    lograte=np.log(a.RATE[1:])
    lp=-.5*((lograte+.2)/.46)**2
    lp-=logsumexp(lp)
    bayes=ll[:,0]-logsumexp(ll[:,1:]+lp,axis=1)
    rho=expit(bayes-np.log(7.))
    with np.load(d.H/'evidence'/f'{root}.npz',allow_pickle=False)as u:
        original=u['physical'].astype(float)
        post=u['gru'].astype(float)
    alt=original*(1.-rho[:,None]);alt[:,-1]+=rho
    alt=alt/alt.sum(1,keepdims=True)
    q=sc.analyze(obs,alt,bank)
    with np.load(d.H/'reports'/f'{root}_paired.npz',allow_pickle=False)as u:
        physical=u['physical'];gru=u['gru']
        np.testing.assert_allclose(sc.analyze(obs,original,bank)['primary'],physical,atol=1.e-9)
    # Error origin and conditional calibration; all splits were already seen.
    grp={};kinds=obs['law']
    for name,sel in {'all':kinds>=0,'hold':kinds==0,'other':kinds>0}.items():
        z=q['primary'][sel]
        grp[name]=dict(n=int(sel.sum()),physical=float(physical[sel].mean()),gru=float(gru[sel].mean()),
              physical_spike=float(z.mean()),gru_vs_spike=sc.compare(z,gru[sel],1),
              spike_mass=float(rho[sel].mean()),contribution=float((physical-gru)[sel].sum()/len(kinds)))
    # Perfect knowledge of surviving scalar but same interpolation grid, isolates discretisation.
    g=obs['survive'].astype('d')[:,None]
    import p1_physics as ph
    teacher=sc.analyze(obs,ph.grid_mass(g,np.ones_like(g)),bank)
    # Mean absolute outliers and common identity across all four actions.
    return str(root),dict(results=grp,interpolation_floor=float(teacher['primary'].mean()),
           worsen_above_01=int((gru-physical>.1).sum()),improve_above_01=int((physical-gru>.1).sum()),
           worst_increase=float(max(gru-physical)),worst_decrease=float(max(physical-gru)),
           spike_coverage=float(q['coverage'].mean()),spike_tail=float(np.sort(q['primary'])[-205:].mean()))
@t.inference_mode()
def permutation(root):
    obs=d.data(root)
    # Reorder complete independent calibration episodes, keeping the current query last.
    # Recompute physical summaries, not just the visible tokens.
    perm=[7,6,5,4,3,2,1,0,8]
    x=fw.observed(obs['context'][:512,perm],obs['obs'][:512,perm])
    X,w,j=fw.encode(x)
    original=b.ph(obs)[:512]
    np.testing.assert_allclose(w,original,atol=3.e-6)
    bank=a.tables()[0][:,::2]
    result={}
    for kind in ['signed','plain','gru']:
        q=fw.model(kind,4111,'cuda')
        pr=t.as_tensor(w,device='cuda')
        val=q(t.as_tensor(X,device='cuda'),pr,net.features(pr)).cpu().numpy()
        with np.load(d.H/'evidence'/f'{root}.npz',allow_pickle=False)as g:old=g[kind][0,:512]
        out=sc.grouped(val.astype(float),j,bank)
        ref=sc.grouped(old.astype(float),j,bank)
        z=sc.rms(out[:,1:,1:,:,0]-ref[:,1:,1:,:,0])*sc.UNIT
        result[kind]=dict(mean_mrad=float(z.mean()),p95=float(np.percentile(z,95)))
    return result
if __name__=='__main__':
    old.setup(4111)
    with ThreadPoolExecutor(4)as pool:
        handles=[pool.submit(audit,r) for r in d.ROOTS]
        checks={str(r):permutation(r) for r in d.ROOTS}
        result=dict(h.result() for h in handles)
    timing=summarize_timing()
    report=dict(scope='P1D post-hoc only',hardware=False,sealed=False,signatures=[*d.digest(),a.hashfile(__file__),
          a.hashfile(d.H/'reports'/'replicate.json')],timing_ms=timing,reverse8=checks,diagnostics=result)
    a.safe_json(d.H/'reports'/'diagnose.json',report)
    for k,v in result.items():print(k,v['results']['all'],flush=True)
    print(timing)
