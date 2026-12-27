"""Original-policy reference distribution. Only the simulation evaluator can clone the full initial state."""
from base39 import *
import coupling39 as ex
from coupling39 import replay,sim,profile,LOOP,SPEC,SIGMA,PILOT,KINDS,POLICY
from coupling_score39 import panels

D=ex.BASE/"rank"
D.mkdir(exist_ok=True)
R=ex.BASE/"report"
REGISTRY=D/"frozen.json"
WARM=16
SAMPLE=39
SCALE=.01
ALPHA=.05


def paths(tag):
    return [D/(tag+suffix)for suffix in (".npz",".json")]


def source():
    return {**ex.origin(),**signed(__file__,SRC/"coupling_score39.py")}


def noise(tag,k,n):
    rng=np.random.default_rng([391102,SPEC[tag][0],k])
    y=rng.normal(size=(n//2,20,3))*SIGMA
    return np.repeat(y,2,0)


def training(base):
    # base shape program, parent, repeat, arm, all costs
    assert base.shape[2:]==(55,2,13)
    w=base[:,:,:WARM,:,1:]
    rest=base[:,:,WARM:,:,1:]
    center=w.mean(2,keepdims=True)
    scale=w.std(2,ddof=1,keepdims=True).clip(min=SCALE)
    values=((rest-center)/scale).max((-1,-2))
    return center,scale,values


def apply(center,scale,reference,experiment):
    score=((experiment[...,1:]-center)/scale).max((-1,-2))
    count=(reference[:,:,None]>=score[...,None]).sum(-1)
    ranks=1+count
    flag=ranks<=int((SAMPLE+1)*ALPHA)
    assert flag.shape==experiment.shape[:3] and np.isfinite(score).all()
    return score,flag,ranks


def check_order():
    # Exact enumeration of which member of a fixed exchangeable multiset is treated as the new one.
    rng=np.random.default_rng(391110)
    y=rng.normal(size=(512,SAMPLE+1))
    y[0]=0.
    y[1:128]=np.round(y[1:128],1)
    ranks=(y[:,None,:]>=y[:,:,None]).sum(-1)
    passed=ranks<=2
    assert not passed[0].any() and (passed.sum(1)<=2).all()and (passed[128:].sum(1)==2).all()
    return dict(families=len(y),entries=int(y.size),ties=128,maximum=int(passed.sum(1).max()))


def reference(tag):
    v0,h0=ex.data(tag),ex.data(tag,True)
    size=12 if tag==PILOT else len(v0["cmd"][0])
    values=[]
    seen=set()
    for k in range(WARM+SAMPLE):
        a=noise(tag,k,size)
        assert digest(a)not in seen
        seen.add(digest(a))
    for i,kind in enumerate(KINDS):
        take=lambda x:ex.fc.subset(profile(x,i),slice(0,size))
        v,h=take(v0),take(h0)
        rows=[]
        for k in range(WARM+SAMPLE):
            y=noise(tag,k,size)
            x,cost=replay.baseline(kind,v,dict(h,noise=y))
            other=sim.costs(x[:,None],v["ref"][:,:20].astype("d"),h["past"])[:,0]
            np.testing.assert_allclose(other,cost,rtol=0.,atol=1.e-9)
            rows.append(cost)
        values.append(np.stack(rows))
        print(tag,kind,len(rows),size,flush=True)
    scores=np.stack(values)
    first,record=paths(tag)
    layout=scores.reshape(4,55,size//2,2,13).swapaxes(1,2)
    center,scale,rest=training(layout)
    save(first,base=layout,center=center,scale=scale,calibration=rest)
    write(record,dict(source=source(),output=sha(first),observations=int(np.prod(scores.shape[:3])),
          tag=tag,dataset=sha(ex.closed.data.files(tag)[2]),noise_signatures=len(seen)))


def seal():
    rows={}
    count=0
    for tag in LOOP:
        f,r=paths(tag)
        verify=read(r)
        assert verify["output"]==sha(f)and verify["source"]==source()
        rows[tag]=sha(r)
        count+=verify["observations"]
    assert count==1802240
    write(REGISTRY,dict(files=rows,rollouts=count,order=check_order(),source=source()))
    print("reference trajectories",count,flush=True)


def scores(tag):
    f,r=paths(tag)
    if tag!=PILOT:
        assert read(REGISTRY)["files"][tag]==sha(r)
    assert sha(f)==read(r)["output"] and read(r)["source"]==source()
    values=load(f)
    center,scale,ref=training(values["base"])
    for k,v in zip(("center","scale","calibration"),(center,scale,ref),strict=True):
        np.testing.assert_array_equal(v,values[k])
    def read_case(m):
        return load(ex.paths(tag,m)[0])if tag==PILOT else ex.get(tag,m)
    base=read_case("dev")
    same=panels(base["cost"])
    nominal,hit0,_=apply(center,scale,ref,same)
    rows=[]
    levels=[]
    for key in POLICY:
        if key=="selected"and tag==PILOT:
            continue
        current=read_case(key)
        cost=panels(current["cost"])
        diff=cost-same
        gain=-diff[...,0]
        trigger=panels((abs(current["command"]-base["command"])>sim.EPS).any(-1)).any(-1)
        y,flag,number=apply(center,scale,ref,cost)
        # Check the order independently against the second largest, with strict inequality on ties.
        cutoff=np.sort(ref,axis=-1)[:,:,-2:]
        np.testing.assert_array_equal(flag,y>cutoff[:,:,:1])
        if key=="dev":
            assert not trigger.any() and (flag==hit0).all()
        risk=(diff[...,1:]>sim.EPS).any(-1)
        for i,driver in enumerate(KINDS):
            spec=dict(group=tag,program=driver,method=key)
            total=int(trigger[i].size)
            asked=int(trigger[i].sum())
            both=int((trigger[i]&flag[i]).sum())
            rows.append(dict(**spec,parents=total//ex.REPS,repetitions=ex.REPS,changed=asked,marked=int(flag[i].sum()),
                  reference_marked=int(hit0[i].sum()),marked_changed=both,rate=flag[i].mean(),
                  excess_rate=flag[i].mean()-hit0[i].mean(),when_changed=both/asked if asked else "",
                  paired_bad=risk[i].any(-1).mean(),gain_mrad=gain[i].mean(),
                  qualified_mrad=np.where(risk[i],0.,gain[i]).mean(),
                  median_score=np.median(y[i]),score95=np.quantile(y[i],.95),score99=np.quantile(y[i],.99),
                  median_reference=np.median(nominal[i]),median_rank=np.median(number[i])))
            for j,label in enumerate(sim.COST_NAMES[1:],start=1):
                delta=diff[i,:,:,:,j]
                always=cost[i,:,:,:,j]
                raw=same[i,:,:,:,j]
                levels.append(dict(**spec,metric=label,entries=delta.size,
                     mean=always.mean(),mean_increment=delta.mean(),mean_positive=delta.clip(min=0.).mean(),
                     absolute_q95=np.quantile(always,.95),baseline_q95=np.quantile(raw,.95),
                     delta_q95=np.quantile(delta,.95),delta_maximum=delta.max(),
                     scale=np.median(scale[i,...,j-1])))
    return rows,levels


def diagnose():
    reference(PILOT)
    rows,levels=scores(PILOT)
    base=[a for a in rows if a["method"]=="dev"]
    write(R/"noise_pilot.json",dict(check_order=check_order(),rows=len(rows),components=len(levels),
        flagged=sum(x["marked"]for x in base),expected_runs=4*ex.REPS*6,
        trajectories=read(paths(PILOT)[1])["observations"],source=source()))
    print(len(rows),len(levels),flush=True)


def report():
    all0=[]
    parts=[]
    for tag in LOOP:
        a,b=scores(tag)
        all0.extend(a)
        parts.extend(b)
        print(tag,len(a),len(b),flush=True)
    summary=[]
    metrics=[]
    for name in POLICY:
        rows=[v for v in all0 if v["method"]==name]
        assert len(rows)==32
        counts={k:sum(v[k]for v in rows)for k in ("marked","changed","marked_changed","reference_marked")}
        summary.append(dict(method=name,parents=4096,programs=4,repeats=8,observations=131072,**counts,
              given_changed=counts["marked_changed"]/counts["changed"]if counts["changed"]else "",
              **{k:np.mean([v[k]for v in rows])for k in ("rate","excess_rate","paired_bad","gain_mrad","qualified_mrad")}))
        for metric in sim.COST_NAMES[1:]:
            details=[v for v in parts if v["metric"]==metric and v["method"]==name]
            assert len(details)==32
            metrics.append(dict(method=name,component=metric,groups=len(details),
               rows=sum(a["entries"]for a in details),maximum=max(a["delta_maximum"]for a in details),
               **{k:np.mean([a[k]for a in details])for k in ("mean","mean_increment","mean_positive",
                      "absolute_q95","baseline_q95","delta_q95","scale")}))
    for name,rows in (("cells",all0),("components",metrics),("summary",summary)):
        export(R/f"noise_{name}.csv",rows)
    write(R/"noise_check.json",dict(loaded=sha(REGISTRY),subjects=len(POLICY),shots=ex.REPS,
          source=source(),references=read(REGISTRY)["rollouts"],rows=len(all0),stages=len(parts)))
    print("full",len(all0),len(parts),flush=True)


if __name__=="__main__":
    task=sys.argv[1]
    if task in LOOP:
        reference(task)
    else:
        {"pilot":diagnose,"lock":seal,"score":report}[task]()
