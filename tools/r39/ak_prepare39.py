"""No hardware I/O. Produce a ten-step preview before the latest response in the AK60 logs."""
from base39 import *
import ak_budget39 as clock
from ak_budget39 import WAVES,ak,report
from jobs39 import job,run
from forecast39 import network,predict,setup,fingerprint
import forecast39 as sim

ROOT=clock.R/"dual"
R=ROOT/"report"
R.mkdir(parents=True,exist_ok=True)
LOCK=ROOT/"forecasts.json"
PILOT=R/"ak_advance_pilot.json"
NAMES=("joint","single","neural")
PAIRS=[(m,s)for m in NAMES for s in SEEDS]
STATIC=[Path(a.__file__)for a in (ak,ak.fit37,clock,sim,sim.net,sim.net.prev,sim.net.prev.base,
    ak.fit37.motor,ak.fit37.motor.fit.bank,ak.fit37.motor.fit)]+clock.STATIC


def source():
    return {**clock.source(),**dict(model_inputs=signed(__file__,*STATIC),
                 calibration_length=48,cutoff=-2,commands=-1,history=156)}


def read_raw(wave):
    events=ak.wave.read(clock.SOURCE)
    return [clock.dataset(events,wave,k)for k in (1,2,3)]


def assemble(row,wave,j):
    n=len(j)
    assert j.min()>=160
    hist=j[:,None]+np.arange(-157,-1)
    given=row["command"][j-1]
    times=row["clock"][j-1]
    future=np.array([[np.deg2rad(ak.position(wave,t+.020*h)-ak.CENTER)for h in range(1,11)]for t in times])
    path=np.column_stack((given,future))[:,None]
    assert path.shape==(n,1,11)
    return dict(cmd=row["command"][hist],packet=row["packet"][hist],open=path)


def visit(wave,pilot=False):
    trials=[]
    tests=0
    for raw in read_raw(wave):
        j=clock.windows(wave)
        if pilot:
            j=j[[0,len(j)//2,-1]]
        obs=assemble(raw,wave,j)
        _,check=clock.positioning(raw,wave,1,"plan",j)
        np.testing.assert_array_equal(obs["open"][:,0,1:],check)
        np.testing.assert_array_equal(obs["cmd"][:,-1],raw["command"][j-2])
        np.testing.assert_array_equal(obs["packet"][:,-1],raw["packet"][j-2])
        for m,c in enumerate(j):
            # Actual time/command from c onward and packet from c-1 onward cannot affect slow inputs.
            alt={k:v.copy() for k,v in raw.items()}
            alt["command"][c:]-=.04
            alt["packet"][c-1:]+=320.
            alt["clock"][c:]+=177.
            alt["sent"][:]=alt["arrived"][:]=0
            alt["reception"][:]=0.
            also=assemble(alt,wave,np.array([c]))
            for name,x in obs.items():
                np.testing.assert_array_equal(x[m],also[name][0])
            tests+=1
        trials.append(obs)
    return {k:np.concatenate([q[k]for q in trials])for k in trials[0]},tests


def prepare_inputs(v):
    assert v["cmd"].shape[1]==156 and v["packet"].shape[1:]==(156,3)
    assert set(v)=={"cmd","packet","open"}
    params=ak.fit37.calibration(v["cmd"],v["packet"])
    return {**v,**{"fit_"+k:x for k,x in params.items()}}


def input_files(wave):
    a=ROOT/("prior_"+wave+".npz")
    return a,a.with_suffix(".json")


def prepare(wave):
    ak.fit37.motor.setup()
    v,count=visit(wave)
    a,r=input_files(wave)
    save(a,**prepare_inputs(v))
    write(r,dict(source=source(),trials=count,wave=wave,inputs=sha(a)))
    print(wave,count,flush=True)


def files(m,s,wave):
    a=ROOT/f"early_{m}_{s}_{wave}.npz"
    return a,a.with_suffix(".json")


def run_model(v,model,m):
    x=predict(m,model,v,True)["sensor"]
    assert x.shape==(len(v["cmd"]),11,3)
    assert np.isfinite(x).all()
    return x


def forecast(m,s):
    setup()
    s=int(s)
    assert (m,s)in PAIRS
    model=network(m,s)
    sig=fingerprint(m,s)
    for wave in WAVES:
        f,h=input_files(wave)
        assert read(h)==dict(source=source(),trials=3*len(clock.windows(wave)),wave=wave,inputs=sha(f))
        y=run_model(load(f),model,m)
        a,r=files(m,s,wave)
        save(a,preview=y)
        write(r,dict(source=source(),prior=sha(h),seed=s,method=m,model=sig,forecast=sha(a)))
        print(wave,m,s,y.shape,flush=True)


def seal():
    versions={}
    for m,s in PAIRS:
        for wave in WAVES:
            f,h=input_files(wave)
            assert read(h)["inputs"]==sha(f)
            a,r=files(m,s,wave)
            assert read(r)==dict(source=source(),prior=sha(h),seed=s,method=m,
                             model=fingerprint(m,s),forecast=sha(a))
            versions[r.name]=sha(r)
    write(LOCK,dict(source=source(),receipts=versions,
                   histories={wave:sha(input_files(wave)[1])for wave in WAVES}))
    print(len(versions),flush=True)


def get(m,s,wave):
    a,r=files(m,s,wave)
    assert sha(r)==read(LOCK)["receipts"][r.name]and read(r)["forecast"]==sha(a)
    return load(a)["preview"]


def pilot():
    ak.fit37.motor.setup()
    tests=0
    data=[]
    for wave in WAVES:
        v,count=visit(wave,True)
        data.append(prepare_inputs(v))
        tests+=count
    setup()
    shapes=[]
    for m in NAMES:
        model=network(m,SEEDS[0])
        for v in data:
            a=run_model(v,model,m)
            shapes.append([m,*a.shape])
    write(PILOT,dict(source=source(),future_mutations=tests,forecasts=shapes))
    print(shapes,flush=True)


def graph():
    for wave in WAVES:
        yield job(wave,["ak_prepare39.py","data",wave],input_files(wave),pool="gpu",
                  inputs=[PILOT,clock.CHECK,clock.LOCK],sources=STATIC)
    order=[]
    for m,s in PAIRS:
        label=m+"_"+str(s)
        order.append(label)
        yield job(label,["ak_prepare39.py","forecast",m,s],[v for w in WAVES for v in files(m,s,w)],
                  deps=WAVES,pool="gpu",inputs=[sim.net.files(m,s)[2],PILOT,sim.FROZEN],sources=STATIC)
    yield job("seal",["ak_prepare39.py","seal"],[LOCK],deps=order,sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        assert read(PILOT)["source"]==source()
        run("akadvance",graph(),dict(cpu=1,gpu=3),reserve=27000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"data":prepare,"forecast":forecast,"seal":seal}[op](*sys.argv[2:])
