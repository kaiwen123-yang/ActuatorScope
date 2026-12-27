"""Read signed time series, verify backlog arithmetic, keep measured and no-expiry control separate."""
from base39 import *
from service39 import ROOT, NAMES, CASES, s, version, DUE, file, TIMED, get
import closed38 as sim


def outputs():
    return [ROOT/f"clock_{name}.csv"for name in ("equivalence","time","control","loads","per_tag")]+[ROOT/"clock_report.json"]


def scores(x):
    gain=x[:,0]
    bad=(x[:,1:13]>sim.EPS).any(-1)
    act=x[:,13]>0
    hit=lambda m:m.reshape(-1,2).any(1)
    per=gain.reshape(-1,2).mean(1)
    changed=hit(act)
    tr=changed.sum()
    absorbed=hit(bad&act).sum()
    return dict(arms=len(x),gain_mrad=gain.mean(),qualified_mrad=np.where(bad,0.,gain).mean(),
        bad_cells=int(hit(bad).sum()),changed_cells=int(tr),activated_bad=int(absorbed),
        cond_bad=absorbed/tr if tr else "",large_cells=int(hit((x[:,1:13]>.01).any(1)).sum()),
        hurt=int(hit(gain< -sim.EPS).sum()),worst_mrad=per.min(),lower05_mrad=np.sort(per)[:int(np.ceil(len(per)*.05))].mean())


def timing(t):
    full=t.reshape(-1,9)
    skip=full[:,5].astype(bool)
    late=full[:,4].astype(bool)
    used=full[~skip]
    value=full[:,2]+full[:,3]
    np.testing.assert_allclose(full[:,0]+full[:,1],full[:,2],atol=1.e-9,rtol=0.)
    np.testing.assert_array_equal(late,(full[:,2]+full[:,3])>DUE)
    assert not (skip&~late).any()
    np.testing.assert_allclose(t[...,0,3],0.,rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(t[...,1:,3],np.maximum(0.,t[...,:-1,3]+t[...,:-1,2]-4*DUE),rtol=0.,atol=1.e-7)
    return dict(requests=len(full),skipped=int(skip.sum()),late=int(late.sum()),too_long=int((full[:,2]>DUE).sum()),
       p50_ms=np.median(value),p95_ms=np.quantile(value,.95),p99_ms=np.quantile(value,.99),max_ms=value.max(),
       update95_ms=np.quantile(full[:,0],.95),plan95_ms=np.quantile(used[:,1],.95),mean_paths=used[:,8].mean(),
       completed_max_ms=used[:,2].max(),update_max_ms=full[:,0].max(),
       offered=int(full[:,6].sum()),changed=int(full[:,7].sum()))


def run():
    same=read(ROOT/"parity.json")
    assert same["data"]==sha(ROOT/"parity.csv")and same["signature"]==version()
    lock=read(ROOT/"time_lock.json")
    assert lock["source"]==version()
    panels=table(ROOT/"parity.csv")
    compare=[]
    for m,r,p in CASES:
        if (m,r,p)==CASES[1]:
            continue
        subset=[a for a in panels if a["model"]==m and a["rule"]==r]
        assert len(subset)==1024 and all(int(a["same_pruning"]) for a in subset)
        x=np.array([float(a["applied_delta_rad"])for a in subset])
        compare.append(dict(model=m,rule=r,requests=len(subset),
           cpu_gpu_choice=sum(int(a["different_choice"])for a in subset),
           different_count=sum(int(a["different_count"])for a in subset),
           greater_1u=int((x>1.e-6).sum()),max_applied_rad=x.max(),
           max_offset_rad=max(float(a["max_plan_rad"])for a in subset),pruning_error=0))
    grid=[]
    groups=[]
    max_gap=0.
    for tag in NAMES:
        for k in s.u.KINDS:
            f=file(tag,k)
            assert sha(f)==lock["files"][f.name]
            a=load(f)
            assert a["times"].shape==(5,TIMED*2,2,4,9)
            for q in ("trace","plans"):
                np.testing.assert_array_equal(a[q][0,:,0],a[q][1,:,0])
            delta=a["score"][...,:13]
            # Rebuild actual tracking errors directly from the emitted trajectory.
            v=get(tag)
            i=s.u.KINDS.index(k)
            ref=v["ref"][i,16:16+TIMED*2].astype("d")
            track=1000.*np.sqrt(np.mean((a["trace"][...,4]-ref[None,:,None])**2,axis=-1))
            gap=abs(a["base"][None,:,None,0]-track-delta[...,0])
            max_gap=max(max_gap,float(gap.max()))
            assert max_gap<1.e-9
            for i,(m,r,p)in enumerate(CASES):
                info=dict(group=tag,program=k,model=m,rule=r,prune=int(p),parents=TIMED)
                grid.append(dict(**info,**timing(a["times"][i,:,1]),**scores(a["score"][i,:,1])))
            groups.append(a)
    summary=[]
    control=[]
    burden=[]
    for i,(m,r,p)in enumerate(CASES):
        z={k:np.concatenate([a[k][i]for a in groups])for k in ("score","warm","times")}
        meta=dict(model=m,rule=r,prune=int(p),parents=len(NAMES)*TIMED)
        summary.append(dict(**meta,**timing(z["times"][:,1]),prime50_ms=np.median(z["warm"][:,1]),
                              prime95_ms=np.quantile(z["warm"][:,1],.95)))
        for j,mode in enumerate(("fixed","measured")):
            q=z["score"][:,j]
            control.append(dict(**meta,mode=mode,**scores(q)))
            for col,name in enumerate(sim.COST_NAMES[1:],1):
                d=q[:,col]
                burden.append(dict(**meta,mode=mode,metric=name,affected=int((d>sim.EPS).sum()),
                    mean_delta=d.mean(),p99_delta=np.quantile(d,.99),max_delta=d.max()))
    for f,rows in zip(outputs()[:-1],(compare,summary,control,burden,grid),strict=True):
        export(f,rows)
    write(outputs()[-1],dict(source=sha(__file__),strategy=CASES,timing=sha(ROOT/"time_lock.json"),
            parity=sha(ROOT/"parity.json"),max_gap_mrad=max_gap,files={p.name:sha(p)for p in outputs()[:-1]}))
    print(compare,summary)


if __name__=="__main__":
    run()
