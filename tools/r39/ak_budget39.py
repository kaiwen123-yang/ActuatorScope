"""AK60: response age, strict earlier scheduling, matched cross-wave readouts, and prior-run diagnostics."""
from base39 import *
import score39 as report
from score39 import ak,sensor,WAVES
from jobs39 import job,run

R=OUT/"request"
R.mkdir(exist_ok=True)
SOURCE=ak.AK/"band/events.csv"
LOCK=report.P/"readout.json"
CHECK=R/"ak_clock_checked.json"
DELAYS=(0,1,2,4)
STATIC=[Path(k.__file__)for k in (report,sensor,ak,ak.wave)]


def source():
    # Do not export any raw event or machine identifiers.
    return dict(events=sha(SOURCE),model=sha(LOCK),sources=signed(__file__,*STATIC,
       CODE/"tools/bench/p23_signal.py",CODE/"tools/r38/timing_records38.py"))


def dataset(events,kind,number):
    within=[a for a in events if a["kind"]==kind and int(a["repetition"])==number]
    tx=[r for r in within if r["phase"]=="target_request"]
    rx=[r for r in within if r["phase"]=="response"]
    assert [q["index"]for q in tx]==[q["index"]for q in rx]
    array=lambda v,key:np.array([float(r[key])for r in v])
    sent=np.array([int(r["mono_ns"]) for r in tx])
    arrived=np.array([int(r["mono_ns"]) for r in rx])
    assert (sent<arrived).all()and(arrived[:-1]<sent[1:]).all()
    when=array(tx,"from_req_s")
    time=(arrived-sent[0])*1.e-9
    u=np.deg2rad(array(tx,"target_deg")-ak.CENTER)
    y=np.column_stack([np.deg2rad(array(rx,"raw_deg")-ak.CENTER),
                  np.deg2rad(array(rx,"speed_erpm")/14.),array(rx,"iq_A")])
    assert len(y) in (2726,1726)
    return dict(sent=sent,arrived=arrived,command=u,packet=y,clock=when,reception=time)


def windows(kind):
    return np.arange(160,2600 if kind=="chirp"else 1600,10)


def positioning(raw,kind,delay,mode,indices):
    # Target window starts at indices. The output feature timeline is always indexed relative to that window.
    assert delay in DELAYS and mode in ("plan","hold","oracle")
    cut=indices-delay
    horizon=np.arange(-13,10)
    ordered=raw["command"]
    targets=[]
    for q,j in zip(cut,indices,strict=True):
        last=j+9 if mode=="oracle"else j if mode=="hold"else q
        t=raw["clock"][last]
        known=[ordered[j+i] if j+i<=last else np.deg2rad(ak.position(kind,t+.020*(j+i-last))-ak.CENTER)
              for i in horizon]
        targets.append(known)
    reference=np.array(targets)
    history=cut[:,None]+np.arange(-12,0)
    observed=raw["packet"][history]
    before=raw["command"][history]
    residual=np.stack([observed[...,0]-before,observed[...,1],observed[...,2]],-1)
    rates=np.column_stack([residual[:,-1],residual[:,-3:].mean(1),residual.mean(1)])
    change=np.diff(reference,axis=1)
    features=[]
    for h in range(10):
        temporal=(rates[:,:,None]*np.eye(10)[h]).reshape(len(cut),-1)
        features.append(np.column_stack([change[:,h+1:h+13],temporal]))
    return np.stack(features,1),reference[:,13:]


def verify_clock(raw,kind,idx):
    for delay in DELAYS:
        for m in (("plan",)if not delay else ("plan","hold")):
            a,b=positioning(raw,kind,delay,m,idx)
            for n in (0,len(idx)//2,len(idx)-1):
                j=idx[n]
                test={k:y.copy()for k,y in raw.items()}
                at=j-delay if m=="plan"else j
                test["packet"][j-delay:]+=300.
                test["command"][at+1:]-=.11
                test["clock"][at+1:]+=.029
                c,d=positioning(test,kind,delay,m,np.array([j]))
                np.testing.assert_array_equal(a[n],c[0])
                np.testing.assert_array_equal(b[n],d[0])
    return 21


def fit(fitting,testing,y):
    a,x=fitting
    b,z=testing
    labels=y.copy()
    labels[...,0]-=x
    q=sensor.ridge(a.reshape(-1,a.shape[-1]),labels.reshape(-1,3),b.reshape(-1,b.shape[-1]),.01)
    q=q.reshape(len(b),10,3)
    q[...,0]+=z
    return q


def precision(y,v):
    rms=lambda x:np.sqrt(np.mean(x*x,axis=tuple(range(x.ndim-1))))
    a=rms(y-v)
    h=rms(y[:,-1]-v[:,-1])
    return dict(angle_mrad=1000.*a[0],speed_rad_s=a[1],current_A=a[2],
               end_mrad=1000.*h[0],end_speed_rad_s=h[1],end_current_A=h[2])


def summary(x):
    return dict(n=len(x),minimum=x.min(),p01=np.quantile(x,.01),p05=np.quantile(x,.05),
        median=np.median(x),p95=np.quantile(x,.95),p99=np.quantile(x,.99),maximum=x.max(),
        below1=int((x<1.).sum()),at_least20=int((x>=20.).sum()))


def run_all():
    source_info=source()
    events=ak.wave.read(SOURCE)
    clock=[]
    records=[]
    agreement=[]
    setups={}
    targets={}
    timings={}
    oracle=[]
    verify=0
    conditions=[("plan",d)for d in DELAYS]+[("hold",d)for d in DELAYS[1:]]+[("oracle",0)]
    for kind in WAVES:
        index=windows(kind)
        raw=[dataset(events,kind,i)for i in (1,2,3)]
        old=ak.inputs(kind)
        y=ak.targets(kind)
        targets[kind]=y
        nominal=sensor.design(old,None,"nominal")
        runs=[]
        for j,row in enumerate(raw):
            tx,rx=row["sent"],row["arrived"]
            assert len(index)*3==len(y)
            ix=slice(j*len(index),(j+1)*len(index))
            np.testing.assert_array_equal(y[ix],row["packet"][index[:,None]+np.arange(10)])
            verify+=verify_clock(row,kind,index)
            gaps=dict(cycle=np.diff(tx),response=rx-tx,remaining=tx[1:]-rx[:-1],recent=tx[index]-rx[index-1])
            for lag in DELAYS[1:]:
                gaps["pipeline"+str(lag)]=tx[index]-tx[index-lag]
            for name,ns in gaps.items():
                clock.append(dict(wave=kind,record=j+1,interval=name,**summary(ns*1.e-6)))
                timings.setdefault((kind,name),[]).append(ns*1.e-6)
            methods={}
            for m,delay in conditions:
                a,b=positioning(row,kind,delay,m,index)
                if m=="plan"and not delay:
                    np.testing.assert_array_equal(a,nominal[ix])
                    np.testing.assert_array_equal(b,old["open"][ix,0])
                methods[m,delay]=a,b
                command=row["command"][index[:,None]+np.arange(10)]
                nominal_gap=1000.*np.sqrt(np.mean((b-command)**2))
                actual_gap=1000.*np.max(abs(b-command))
                oracle.append(dict(wave=kind,record=j+1,mode=m,lead=delay,targets=b.size,
                             rms_mrad=nominal_gap,maximum_mrad=actual_gap))
            runs.append(methods)
            # A retrospective repeatability check. These complete peer records are not available at prediction time.
            points=index[:,None]+np.arange(10)
            times=row["reception"][points].reshape(-1)
            other=[]
            for q in range(3):
                if q==j:
                    continue
                x=raw[q]["reception"]
                assert times.min()>x.min() and times.max()<x.max()
                other.append(np.stack([np.interp(times,x,ch)for ch in raw[q]["packet"].T],-1).reshape(-1,10,3))
            approx=np.mean(other,axis=0)
            agreement.append(dict(wave=kind,record=j+1,windows=len(index),**precision(y[ix],approx)))
        for m,k in conditions:
            setups[kind,m,k]=tuple(np.concatenate(vals)for vals in zip(*(row[m,k]for row in runs),strict=True))
    for (kind,name),rows in timings.items():
        clock.append(dict(wave=kind,record="all",interval=name,**summary(np.concatenate(rows))))
    diffs=[]
    for j,kind in enumerate(WAVES):
        opposite=WAVES[1-j]
        y=targets[kind]
        path=report.P/f"readout_{kind}.npz"
        assert sha(path)==read(LOCK)["files"][kind]
        frozen=load(path)
        variants={}
        for mode,k in conditions:
            out=fit(setups[opposite,mode,k],setups[kind,mode,k],targets[opposite])
            variants[mode,k,0]=out
            if mode=="plan" and k==0:
                diffs.append(float(abs(out-frozen["nominal"]).max()))
        for s in SEEDS:
            p,q=[report.check("joint",s,w)["sensor"]for w in (opposite,kind)]
            out=sensor.calibrated(ak.inputs(opposite),targets[opposite],p,ak.inputs(kind),q,"live")
            diffs.append(float(abs(out-frozen["joint_"+str(s)]).max()))
            variants["joint",0,s]=out
        for (mode,k,seed),q in variants.items():
            for idx,ans in enumerate(np.array_split(q,3)):
                a=np.array_split(y,3)[idx]
                records.append(dict(wave=kind,method=mode,lead=k,seed=seed,record=idx+1,windows=len(a),
                         **precision(a,ans)))
    means=[]
    for wave in WAVES:
        for m,k in (*conditions,("joint",0)):
            take=[v for v in records if v["wave"]==wave and v["method"]==m and v["lead"]==k]
            fields=list(take[0])[6:]
            means.append(dict(wave=wave,mode=m,lead=k,records=3,seeds=len(take)//3,windows=3*take[0]["windows"],
                     **{key:np.mean([v[key]for v in take])for key in fields}))
    assert max(diffs)<1.e-10 and source_info==source()
    for name,items in (("timing",clock),("repetition",agreement),("records",records),("means",means),("jitter",oracle)):
        export(R/("ak_window_"+name+".csv"),items)
    write(CHECK,dict(source=source_info,regression=max(diffs),tests=verify,plans=len(records),
          groups=6,queries=sum(len(windows(w))*3 for w in WAVES)))
    print(verify,len(records),max(diffs),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="run":
        run_all()
    else:
        items=[job("one",["ak_budget39.py","run"],[CHECK,*[R/f"ak_window_{q}.csv"for q in
             ("timing","repetition","records","means","jitter")]],inputs=[LOCK],
             sources=[*STATIC,CODE/"tools/r38/timing_records38.py",CODE/"tools/bench/p23_signal.py"])]
        run("akclock",items,dict(cpu=1,gpu=1),check="--check"in sys.argv)
