"""Replay all admissible AK60 windows with a one-visit, two-rate host readout. No hardware I/O."""
from base39 import *
from jobs39 import job,run
import time
import ak_fast39 as fast
from ak_fast39 import ak,clock,base,WAVES,R,ROOT,mask,key
STATIC=[Path(fast.__file__),*fast.STATIC]
PILOT=R/"ak_stream_pilot.json"
FINAL=R/"ak_stream_check.json"


def source():
    return {**fast.source(),**dict(replay=signed(__file__,*STATIC))}


def indices(wave):
    old=clock.windows(wave)
    rows=np.arange(old.min(),old.max()+1)
    np.testing.assert_array_equal(rows[::10],old)
    return rows


def measurements(wave,r):
    records=ak.wave.read(clock.SOURCE)
    return [x for x in records if x["kind"]==wave and int(x["repetition"])==r and x["phase"]=="response"]


class Preview:
    """Stateless coefficients. The only mutable inference state is a single outstanding slow result."""
    def __init__(self,wave,coef,gain):
        assert coef.shape==(103,3)and gain.shape==(3,30)
        self.wave=wave
        self.bias=coef[0].copy()
        self.impulse=coef[1:13].copy()
        self.history=coef[13:].reshape(9,10,3).copy()
        self.gain=gain.copy()
        self.pending=None

    def begin(self,orders,packets,tau):
        if self.pending is not None:
            raise RuntimeError("Resolve the previous request before overwriting the plan.")
        assert orders.shape==(13,)and packets.shape==(12,3)
        if not (np.isfinite(packets).all() and np.isfinite(orders).all()and np.isfinite(tau)):
            raise ValueError("Invalid earlier history.")
        # The 13th requested command is known but its feedback is still absent.
        target=np.deg2rad(np.array([ak.position(self.wave,tau+.020*(i+1))for i in range(10)])-ak.CENTER)
        step=np.diff(np.concatenate((orders,target)))
        residual=packets.copy()
        residual[:,0]-=orders[:-1]
        held=residual[-1].copy()
        anchor=held.copy()
        anchor[0]+=orders[-1]
        summary=np.concatenate([held,(residual[-2:].sum(0)+held)/3.,(residual[1:].sum(0)+held)/12.])
        response=(summary@self.history.reshape(9,30)).reshape(10,3)+self.bias
        for h in range(10):
            response[h]+=step[h+1:h+13]@self.impulse
        response[:,0]+=target
        self.pending=(response.reshape(30),anchor)

    def finish(self,packet):
        if self.pending is None:
            raise RuntimeError("No outstanding earlier request.")
        at=float(packet["raw_deg"])
        speed=float(packet["speed_erpm"])
        current=float(packet["iq_A"])
        y=np.array([np.deg2rad(at-ak.CENTER),np.deg2rad(speed/14.),current])
        if not np.isfinite(y).all():
            raise ValueError("Non-finite packet.")
        prepared,anchor=self.pending
        self.pending=None
        return fast.fast(prepared,anchor,self.gain,y)


def instance(wave,params=None):
    k=key("nominal",0,7)
    if params is None:
        params=fast.locked(wave)
    return Preview(wave,params[k+"_coef"],params[k+"_gain"])


def previous(view,j):
    return view["command"][j-13:j],view["packet"][j-13:j-1],view["clock"][j-1]


def pilot():
    counts=0
    worst=0.
    for w in WAVES:
        model=instance(w)
        targets=fast.locked(w)[key("nominal",0,7)]
        raw=base.read_raw(w)
        for rr,row in enumerate(raw):
            rx=measurements(w,rr+1)
            for offset,j in enumerate(clock.windows(w)):
                model.begin(*previous(row,j))
                if offset==0:
                    try:
                        model.begin(*previous(row,j))
                        raise AssertionError("unresolved plan overwritten")
                    except RuntimeError:
                        pass
                    try:
                        model.finish(dict(raw_deg=np.nan,speed_erpm=0.,iq_A=0.))
                        raise AssertionError("invalid packet accepted")
                    except ValueError:
                        pass
                y=model.finish(rx[j-1])
                ref=np.split(targets,3)[rr][offset]
                worst=max(worst,float(abs(y-ref).max()))
                counts+=1
                if offset==0:
                    try:
                        model.finish(rx[j-1])
                        raise AssertionError("repeated packet accepted")
                    except RuntimeError:
                        pass
    assert worst<1.e-10 and counts==1164
    write(PILOT,dict(source=source(),reference=sha(fast.LOCK),rows=counts,worst=worst,
             checks=["no overwrite","reject nonfinite","one response per plan"]))
    print(counts,worst,flush=True)


def recost(wave):
    other=WAVES[1-WAVES.index(wave)]
    inputs=[clock.positioning(v,other,0,"plan",clock.windows(other))for v in base.read_raw(other)]
    fitting=tuple(np.concatenate(z)for z in zip(*inputs))
    truth=ak.targets(other)
    return fitting,truth


def files(wave):
    p=ROOT/f"stream_{wave}.npz"
    return p,p.with_suffix(".json")


def replay(wave):
    params=fast.locked(wave)
    model=instance(wave,params)
    fitting,truth=recost(wave)
    j=indices(wave)
    records=[]
    worst=0.
    for record,row in enumerate(base.read_raw(wave)):
        rx=measurements(wave,record+1)
        n=len(j)
        # Immediate full-resolution inputs and stale inputs in the same observation convention.
        v=fast.collect(row,wave,j)
        actual=fast.latest(row,j)
        sync=clock.fit(fitting,clock.positioning(row,wave,0,"plan",j),truth)
        q={}
        for code in (0,7):
            a,b=fast.feature(v,code,None,actual)
            k=key("nominal",0,code)
            co=params[k+"_coef"]
            val=a@co[1:]+co[0]
            val[...,0]+=b
            q[code]=val
        for i in j[:64]:
            model.begin(*previous(row,i))
            model.finish(rx[i-1])
        output=np.empty((n,10,3))
        latency=np.empty((n,2),dtype=np.int64)
        timer=time.perf_counter_ns
        for ix,c in enumerate(j):
            t0=timer()
            model.begin(*previous(row,c))
            t1=timer()
            result=model.finish(rx[c-1])
            t2=timer()
            output[ix]=result
            latency[ix]=t1-t0,t2-t1
        err=float(np.max(abs(output-q[7])))
        worst=max(worst,err)
        assert err<1.e-10
        t=row["sent"][j]-row["sent"][j-1]
        a=row["arrived"][j-1]-row["sent"][j-1]
        assert (t>a).all()and(a>0).all()
        # Without these offline schedule variables the prediction is already complete.
        records.append(dict(current=output,stale=q[0],sync=sync,elapsed=latency,period=t,arrival=a))
    p,r=files(wave)
    save(p,**{k:np.stack([x[k]for x in records])for k in records[0]})
    write(r,dict(source=source(),inputs=sha(fast.LOCK),rows=3*len(j),worst=worst,prediction=sha(p)))
    print(wave,3*len(j),worst,flush=True)


def analyze():
    timing=[]
    scores=[]
    gains=[]
    receipts={}
    for wave in WAVES:
        j=indices(wave)
        p,r=files(wave)
        assert read(r)["prediction"]==sha(p) and read(r)["source"]==source()
        receipts[wave]=sha(r)
        data=load(p)
        actual=base.read_raw(wave)
        for ix,row in enumerate(actual):
            truth=row["packet"][j[:,None]+np.arange(10)]
            for kind,pick in (("all",np.ones(len(j),bool)),("old",j%10==0),("additional",j%10!=0)):
                gap=(data["period"][ix]-data["arrival"][ix])[pick]
                interval=data["period"][ix][pick]
                response=data["arrival"][ix][pick]
                slow,new=data["elapsed"][ix][pick].T
                slack=interval-np.maximum(response,slow)-new
                z=dict(wave=wave,record=ix+1,group=kind,visits=int(pick.sum()))
                timing.append(dict(**z,p50_gap_us=np.median(gap)*.001,min_gap_us=gap.min()*.001,
                         p50_prepare_us=np.median(slow)*.001,p95_prepare_us=np.quantile(slow,.95)*.001,
                         max_prepare_us=slow.max()*.001,p50_fast_us=np.median(new)*.001,
                         p95_fast_us=np.quantile(new,.95)*.001,max_fast_us=new.max()*.001,
                         late_prepare=int((slow>=response).sum()),late_fast=int((new>=gap).sum()),
                         late_total=int((slack<=0).sum()),min_slack_us=slack.min()*.001))
                rates={}
                for m in ("stale","sync","current"):
                    out=clock.precision(truth[pick],data[m][ix,pick])
                    rates[m]=out
                    scores.append(dict(**z,mode=m,**out))
                a,b,c=[rates[m]["current_A"]for m in ("stale","sync","current")]
                assert a>b
                gains.append(dict(**z,recovery=(a-c)/(a-b),angle_increase_mrad=
                   rates["current"]["angle_mrad"]-rates["sync"]["angle_mrad"],current_increase_mA=(c-b)*1000.))
    assert sum(a["visits"]for a in timing if a["group"]=="all")==11586
    assert sum(a["visits"]for a in timing if a["group"]=="old")==1164
    for k,items in (("timing",timing),("error",scores),("gain",gains)):
        export(R/("ak_stream_"+k+".csv"),items)
    write(FINAL,dict(source=source(),predictions=receipts,groups=6,windows=11586,additional=10422,
         pending=int(sum(a["late_total"]for a in timing if a["group"]=="all"))))
    print("late",read(FINAL)["pending"],flush=True)


def graph():
    for wave in WAVES:
        yield job(wave,["ak_stream39.py","replay",wave],files(wave),
                    inputs=[fast.LOCK,fast.FINAL,PILOT],sources=STATIC)
    yield job("score",["ak_stream39.py","score"],[FINAL,*[R/f"ak_stream_{k}.csv" for k in ("error","timing","gain")]],
               deps=WAVES,sources=STATIC,inputs=[fast.LOCK])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(PILOT)["source"]==source()
        run("akstream",graph(),dict(cpu=1,gpu=1),check="--check"in sys.argv)
    else:
        {"pilot":pilot,"replay":replay,"score":analyze}[cmd](*sys.argv[2:])
