"""Offline two-rate packet prediction. Latest feedback only modifies three columns of the slow result."""
from base39 import *
import time
import ak_prepare39 as base
from ak_prepare39 import ROOT,R,ak,clock,WAVES,PAIRS
from jobs39 import job,run

STATIC=[Path(base.__file__),*base.STATIC,CODE/"tools/r38/timing_records38.py"]
CHECK=R/"ak_fast_pilot.json"
LOCK=ROOT/"readouts.json"
FINAL=R/"ak_fast_scored.json"
LABELS=("none","a","w","aw","i","ai","wi","awi")
CONFIG=[("nominal",0,b)for b in range(8)]+[(m,s,7)for m,s in PAIRS]
assert len(CONFIG)==17
COUNTS=(1,3,12)


def source():
    return {**base.source(),**dict(fitting=signed(__file__,*STATIC))}


def key(m,s,b):
    return f"{m}_{s}_{LABELS[b]}"


def mask(code):
    return np.array([bool(code&(1<<i))for i in range(3)])


def collect(row,wave,j):
    # anchor and slow statistics only consult y through j-2. Targets come from the preset waveform.
    x,targets=clock.positioning(row,wave,1,"plan",j)
    previous=j[:,None]+np.arange(-13,-1)
    v=row["packet"][previous].copy()
    v[...,0]-=row["command"][previous]
    anchor=v[:,-1].copy()
    anchor[:,0]+=row["command"][j-1]
    prior=np.concatenate((v[:,1:],v[:,-1:]),1)
    means=lambda a:np.stack([a[:,-p:].mean(1)for p in COUNTS],1)
    stale,preview=means(v),means(prior)
    np.testing.assert_allclose(stale.reshape(len(j),9),x[:,0,12::10],atol=1.e-14,rtol=0.)
    return dict(change=x[:,:,:12],targets=targets,anchor=anchor,stale=stale,preview=preview)


def latest(row,j):
    return row["packet"][j-1]


def feature(view,code,extra,feedback=None):
    raw=np.where(mask(code),view["preview"],view["stale"])
    if feedback is not None:
        raw=raw+mask(code)*(feedback-view["anchor"])[:,None,:]/np.array(COUNTS)[None,:,None]
    local=(raw.reshape(len(raw),1,9,1)*np.eye(10)[None,:,None,:]).reshape(len(raw),10,90)
    fields=[view["change"],local]
    if extra is not None:
        data=extra[:,1:].copy().astype("d")
        data[...,0]-=view["targets"]
        fields.append(data)
    return np.concatenate(fields,-1),view["targets"]


def independent(row,wave,j,code):
    # Reconstruct the entire feature matrix using separate delayed and up-to-date packet slices.
    stale,plan=clock.positioning(row,wave,1,"plan",j)
    fresh,_=clock.positioning(row,wave,0,"plan",j)
    keep=np.tile(np.repeat(mask(code),10),3)
    a=stale.copy()
    a[:,:,12:]=np.where(keep[None,None],fresh[:,:,12:],stale[:,:,12:])
    return a,plan


def ridge(fitting,truth,code):
    x,targets=fitting
    a=x.reshape(-1,x.shape[-1])
    y=truth.copy()
    y[...,0]-=targets
    center=a.mean(0)
    unit=a.std(0).clip(1.e-4)
    z=np.column_stack((np.ones(len(a)),(a-center)/unit))
    penalty=np.eye(z.shape[1])*(.01*len(a))
    penalty[0,0]=0.
    w=np.linalg.solve(z.T@z+penalty,z.T@y.reshape(-1,3))
    beta=w[1:]/unit[:,None]
    bias=w[0]-center@beta
    history=beta[12:102].reshape(3,3,10,3)
    mat=(history/np.array(COUNTS)[:,None,None,None]).sum(0).reshape(3,30)
    gain=np.where(mask(code)[:,None],mat,0.)
    return bias,beta,gain


def slow(fitted,query):
    bias,beta,gain=fitted
    x,targets=query
    out=x@beta+bias
    out[...,0]+=targets
    return np.ascontiguousarray(out.reshape(-1,30)),np.ascontiguousarray(gain)


def fast(prepared,anchor,gain,received):
    # All four inputs are already in host memory. One visit, no batch and no instrumentation in the formula.
    return (prepared+(received-anchor)@gain).reshape(10,3)


def measure(view,received,gain,prepared):
    a=view["anchor"]
    return np.stack([fast(prepared[j],a[j],gain,received[j])for j in range(len(a))])


def parts(wave,check=False):
    raw=base.read_raw(wave)
    j=clock.windows(wave)
    packs=[]
    latest_rows=[]
    trials=0
    for row in raw:
        part=collect(row,wave,j)
        end=latest(row,j)
        if check:
            for code in range(8):
                x,y=feature(part,code,None,end)
                a,b=independent(row,wave,j,code)
                np.testing.assert_allclose(x,a,rtol=0.,atol=1.e-13)
                np.testing.assert_array_equal(y,b)
            for i,c in enumerate(j):
                alt={f:x.copy()for f,x in row.items()}
                alt["packet"][c-1:]+=.64
                alt["command"][c:]+=.67
                alt["clock"][c:]+=5.3
                alt["sent"][:]=alt["arrived"][:]=alt["reception"][:]=0
                new=collect(alt,wave,np.array([c]))
                for f,x in part.items():
                    np.testing.assert_array_equal(x[i],new[f][0])
                alt["packet"][c-1]=row["packet"][c-1]
                np.testing.assert_array_equal(latest(alt,np.array([c]))[0],end[i])
                trials+=1
        packs.append(part)
        latest_rows.append(end)
    return {f:np.concatenate([p[f]for p in packs])for f in packs[0]},np.concatenate(latest_rows),trials


def pilot():
    rng=np.random.default_rng(395211)
    worst=0.
    trials=0
    for w in WAVES:
        v,y,t=parts(w,True)
        trials+=t
        # The pilot uses randomized synthetic targets, never its own real future responses.
        truth=rng.normal(size=(len(y),10,3))
        for code in range(8):
            fit=feature(v,code,None,y)
            trained=ridge(fit,truth,code)
            b,g=slow(trained,feature(v,code,None))
            p=measure(v,y,g,b)
            q=clock.fit(fit,fit,truth)
            worst=max(worst,float(abs(p-q).max()))
            h=y.copy()
            h[:,~mask(code)]+=11.
            np.testing.assert_array_equal(p,measure(v,h,g,b))
    assert trials==1164 and worst<=1.e-10
    write(CHECK,dict(source=source(),trials=trials,channels=8,max_error=worst))
    print(trials,worst,flush=True)


def files(w):
    a=ROOT/f"bundle_{w}.npz"
    return a,a.with_suffix(".json")


def design(w):
    other=WAVES[1-WAVES.index(w)]
    left,rx,_=parts(other)
    right,new,_=parts(w)
    y=ak.targets(other)
    items={}
    worst={}
    for m,s,b in CONFIG:
        p,q=[None,None]if s==0 else (base.get(m,s,kind)for kind in (other,w))
        fitting=feature(left,b,p,rx)
        train=ridge(fitting,y,b)
        early,gain=slow(train,feature(right,b,q))
        z=measure(right,new,gain,early)
        expect=clock.fit(fitting,feature(right,b,q,new),y)
        label=key(m,s,b)
        worst[label]=float(abs(expect-z).max())
        items[label+"_coef"]=np.vstack(train[:2])
        items[label+"_slow"]=early
        items[label+"_gain"]=gain
        items[label]=z
    assert max(worst.values())<=1.e-10
    a,r=files(w)
    save(a,**items)
    write(r,dict(source=source(),fitting=other,held=w,coefficients=sha(a),prior=sha(base.LOCK),
          direct=worst,windows=len(new),fit=sha(ak.DIR/(other+"_target.npz"))))
    print(w,len(new),max(worst.values()),flush=True)


def freeze():
    registry={}
    detail={}
    for w in WAVES:
        a,r=files(w)
        q=read(r)
        assert q["source"]==source()and q["coefficients"]==sha(a)and q["held"]==w
        assert q["prior"]==sha(base.LOCK)and q["fitting"]!=w and q["windows"]==3*len(clock.windows(w))
        assert len(q["direct"])==17
        registry[w]=sha(r)
        detail[w]=q["direct"]
    write(LOCK,dict(source=source(),receipts=registry,regression=detail,forecast=sha(base.LOCK)))


def locked(w):
    a,r=files(w)
    assert read(LOCK)["receipts"][w]==sha(r)and read(r)["coefficients"]==sha(a)
    return load(a)


def latency():
    # Eleven sweeps after a fixed warm-up. Includes object creation and two per-call counter reads.
    samples=[]
    epsilon=0.
    for w in WAVES:
        p=locked(w)
        v,y,_=parts(w)
        j=clock.windows(w)
        gaps=np.concatenate([row["sent"][j]-row["arrived"][j-1]for row in base.read_raw(w)])
        rng=np.random.default_rng(395250)
        for m,s,b in [("nominal",0,7),("joint",SEEDS[0],7)]:
            label=key(m,s,b)
            z,mat,a=p[label+"_slow"],p[label+"_gain"],v["anchor"]
            for i in range(96):
                fast(z[i],a[i],mat,y[i])
            elapsed=np.empty((11,len(y)))
            for sweep in range(11):
                for i in rng.permutation(len(y)):
                    start=time.perf_counter_ns()
                    value=fast(z[i],a[i],mat,y[i])
                    elapsed[sweep,i]=time.perf_counter_ns()-start
                    epsilon=max(epsilon,float(np.max(abs(value-p[label][i]))))
            for rep,bucket in [(-1,elapsed),*enumerate(np.split(elapsed,3,axis=1))]:
                budget=gaps if rep<0 else np.split(gaps,3)[rep]
                ns=bucket*1.e-3
                samples.append(dict(wave=w,mode=m,seed=s,record=rep+1,windows=len(budget),calls=ns.size,
                    p50_us=np.median(ns),p95_us=np.quantile(ns,.95),p99_us=np.quantile(ns,.99),
                    max_us=ns.max(),gap_min_us=budget.min()*1.e-3,over=int((bucket>=budget[None]).sum()),
                    distinct_over=int((bucket>=budget[None]).any(0).sum()),over_1ms=int((ns>=1000.).sum())))
    assert epsilon<1.e-10
    export(R/"ak_fast_latency.csv",samples)
    write(R/"ak_fast_time.json",dict(source=source(),max_error=epsilon,updates=1164*11*2,lock=sha(LOCK)))
    print(epsilon,len(samples),flush=True)


def score():
    rows=[]
    av=[]
    checks=[]
    for w in WAVES:
        p=locked(w)
        target=ak.targets(w)
        path=clock.report.P/f"readout_{w}.npz"
        assert read(clock.LOCK)["files"][w]==sha(path)
        sync=load(path)["nominal"]
        methods=[("sync",0,7,sync)]
        for m,s,b in CONFIG:
            methods.append((m,s,b,p[key(m,s,b)]))
        for m,s in PAIRS:
            methods.append(("frozen_"+m,s,0,base.get(m,s,w)[:,1:]))
        for m,s,b,q in methods:
            for i,(v,y)in enumerate(zip(np.split(q,3),np.split(target,3),strict=True)):
                rows.append(dict(wave=w,mode=m,seed=s,latest=LABELS[b],record=i+1,windows=len(v),
                                **clock.precision(y,v)))
        old=table(clock.R/"ak_window_records.csv")
        for rec in rows:
            if rec["wave"]==w and rec["mode"]=="nominal"and rec["latest"]=="none":
                peer=next(x for x in old if x["wave"]==w and x["method"]=="plan"and int(x["lead"])==1
                        and int(x["record"])==rec["record"])
                assert all(abs(rec[k]-float(peer[k]))<1.e-10 for k in list(rec)[6:])
        for m,b in dict.fromkeys((m,b)for m,s,b,q in methods):
            part=[r for r in rows if r["wave"]==w and r["mode"]==m and r["latest"]==LABELS[b]]
            av.append(dict(wave=w,mode=m,latest=LABELS[b],seeds=len(part)//3,records=3,windows=len(target),
               **{k:np.mean([v[k]for v in part])for k in list(part[0])[6:]}))
        for rep in (0,1,2,3):
            get=lambda a,b:next(k for k in (rows if rep else av)if k["wave"]==w and k["mode"]==a
                     and k["latest"]==b and k.get("record",0)==rep)
            orig=get("sync","awi")
            pre=get("nominal","none")
            corrected=get("nominal","awi")
            gap=pre["current_A"]-orig["current_A"]
            assert gap>0.
            ratio=(pre["current_A"]-corrected["current_A"])/gap
            angle=corrected["angle_mrad"]-orig["angle_mrad"]
            checks.append(dict(wave=w,record=rep,recovery=ratio,angle_vs_sync_mrad=angle,
               current_vs_sync_mA=1000.*(corrected["current_A"]-orig["current_A"]),meets=int(ratio>=.9 and angle<=.01)))
    assert len(rows)==162 and len(av)==30
    for k,z in (("records",rows),("mean",av),("gains",checks)):
        export(R/("ak_fast_"+k+".csv"),z)
    write(FINAL,dict(source=source(),lock=sha(LOCK),rows=len(rows),records=6,
         passed=all(t["meets"]for t in checks if not t["record"])))
    print([(t["wave"],t["recovery"])for t in checks if not t["record"]],flush=True)


def graph():
    for w in WAVES:
        yield job(w,["ak_fast39.py","design",w],files(w),inputs=[base.LOCK,CHECK,clock.CHECK],sources=STATIC)
    yield job("lock",["ak_fast39.py","freeze"],[LOCK],deps=WAVES,sources=STATIC)
    yield job("test",["ak_fast39.py","score"],[FINAL,*[R/("ak_fast_"+q+".csv")for q in ("records","mean","gains")]],
              inputs=[clock.R/"ak_window_records.csv",base.LOCK],deps=["lock"],sources=STATIC)
    yield job("time",["ak_fast39.py","latency"],[R/"ak_fast_latency.csv",R/"ak_fast_time.json"],
              inputs=[base.LOCK],deps=["test"],sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("akfast",graph(),dict(cpu=2,gpu=1),check="--check"in sys.argv)
    else:
        {"pilot":pilot,"design":design,"freeze":freeze,"latency":latency,"score":score}[cmd](*sys.argv[2:])
