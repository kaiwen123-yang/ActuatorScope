"""Matched-energy preparation diagnostics. CPU recurrences tested before evaluating parallel trajectories."""
from base39 import *
from jobs39 import job,run
import time
import feedback_plant39 as plant
from feedback_plant39 import phase,bank,d,u,ROOT,R,MENUS,WAVES,t
import phase_plant39 as before
from prepare_score39 import limit,actual_cost

TAGS=d.TRAIN[:2]
PILOT=R/"feedback_match.json"
FINAL=R/"feedback_screen.json"
STATIC=[Path(plant.__file__),Path(before.__file__),*plant.STATIC]
PLACES=ROOT/"analysis"


def source():
    return {**plant.source(),**signed(__file__,*STATIC)}


def inputs(k,n=None):
    v=phase.get(k)
    h=phase.plant(k,"lead","early")
    if n:
        v,h=({j:a[:n]for j,a in x.items()}for x in (v,h))
    return v,h


def pulse_checks():
    results=[]
    for wave in WAVES:
        y=plant.pulse(wave)[5]
        results.append(dict(wave=wave,maximum=abs(y).max(),sum=y.sum(),square=np.square(y).sum(),
               slew=abs(np.diff(y)).max(),slew_square=np.square(np.diff(y)).sum()))
    np.testing.assert_allclose(results[1]["slew_square"],results[2]["slew_square"],atol=1.e-14,rtol=0.)
    np.testing.assert_array_equal(plant.pulse("original"),phase.pulse("lead"))
    return results


def measure():
    t.set_num_threads(1)
    tests=[]
    for k in (d.PILOT,*phase.TEST[:4]):
        n=12
        v,h=inputs(k,n)
        kind=d.KINDS[k]
        plant.kernel(kind)
        for shape in WAVES:
            first=plant.prepare(k,v,h,shape)
            args=(kind,h,first,v["options"],*plant.menu(v["options"]))
            plant.run(*args,detail=True)
            start=time.perf_counter()
            expected,reference=plant.replay(*args)
            tc=time.perf_counter()-start
            times=[]
            for repeat in range(3):
                t.cuda.synchronize()
                start=time.perf_counter()
                actual,trace=plant.run(*args,detail=True)
                times.append(time.perf_counter()-start)
            err=float(abs(expected-actual).max())
            state_error=float(abs(reference[...,4:]-trace[...,4:]).max())
            # Exact comparison of commands and quantized measurements, even if tanh differs by an ulp.
            np.testing.assert_array_equal(reference[...,:4],trace[...,:4])
            assert err<1.e-9 and state_error<1.e-9
            assert trace.shape==(n,7,2,2,33,20,7)
            tests.append(dict(tag=k,program=kind,wave=shape,n=n,candidates=n*924,seconds_host=tc,
                  seconds_device=np.median(times),speedup=tc/np.median(times),price=err,output=state_error))
            print(k,shape,err,state_error,tc,np.median(times),flush=True)
    write(PILOT,dict(source=source(),trials=tests,pulses=pulse_checks(),programs=list(u.KINDS),
              gains=plant.GAINS.tolist(),patterns=list(plant.SLOTS)))


def paths(k,shape):
    return tuple(PLACES/(k+"_"+shape+suffix)for suffix in (".csv","_potential.csv",".json"))


def evaluate(k,shape):
    t.set_num_threads(1)
    assert k in TAGS and shape in WAVES
    v,h=inputs(k)
    n=len(v["cmd"])
    kind=d.KINDS[k]
    plant.kernel(kind)
    first=plant.prepare(k,v,h,shape)
    error=bank.binary(first)
    sensor=first["sensor"]
    same=(sensor[:,:,0]==sensor[:,:,1]).all((2,3))
    momentum=first["end"]
    pulse=np.sqrt(np.mean(first["body"][...,8],axis=3))
    q=plant.menu(v["options"])
    # Exclude compilation. Include stacking, input transfers and synchronized return of all metrics.
    t.cuda.synchronize()
    start=time.perf_counter()
    price,_=plant.run(kind,h,first,v["options"],*q)
    elapsed=time.perf_counter()-start
    check=None
    if shape=="original":
        base=before.charges(k,"lead","early",True)
        check=float(abs(base-price[...,:17,:]).max())
        assert check<1.e-9
        np.testing.assert_array_equal(actual_cost(price[...,:17,:])[3],actual_cost(base)[3])
    rows=[]
    potentials=[]
    for menu,ids in MENUS.items():
        y=price[...,ids,:]
        val,q,g,hit,harm,gaps=actual_cost(y)
        impossible=hit.all(-1)
        support=(~hit).all(3).any(-1)
        for p in range(7):
            rows.append(dict(tag=k,wave=shape,library=menu,slot=p,amplitude=plant.ACTIONS[p],parents=n,
                  identical=float(same[:,p].mean()),privileged_error=float(error[:,p].mean()),
                  mean_q_mrad=float(1000.*abs(momentum[:,p,:,2]).mean()),mean_speed=float(abs(momentum[:,p,:,3]).mean()),
                  mean_reference_mrad=float(1000.*abs(momentum[:,p,:,5]).mean()),prefix_grid_rms_A=float(pulse[:,p].mean()),
                  blocked_arm=float(impossible[:,p].mean()),blocked_direction=float(impossible[:,p].any(2).mean()),
                  shared=float(support[:,p].mean()),admissible_count=float((~hit[:,p]).sum(-1).mean()),
                  best_q=float(q[:,p].max(-1).mean()),common_q=float(q[:,p].mean(2).max(-1).mean())))
        for name,x in (("value",val),("qualified",q),("gain",g)):
            obj,cap=limit(x,same)
            potentials.append(dict(tag=k,wave=shape,library=menu,utility=name,parents=n,
                                   **{a:float(b.mean())for a,b in obj.items()}))
    a,b,r=paths(k,shape)
    export(a,rows)
    export(b,potentials)
    write(r,dict(source=source(),parents=n,program=kind,rows=sha(a),potential=sha(b),old=check,
          duration=elapsed,trajectories=n*7*4*33))
    print(k,shape,check,elapsed,flush=True)


def report():
    details=[]
    upper=[]
    checks=[]
    for k in TAGS:
        for name in WAVES:
            a,b,r=paths(k,name)
            info=read(r)
            assert info["source"]==source()and info["rows"]==sha(a)and info["potential"]==sha(b)
            details.extend(table(a))
            upper.extend(table(b))
            checks.append(dict(tag=k,wave=name,parents=info["parents"],trajectories=info["trajectories"],
                          seconds=info["duration"],old_gap=info["old"]))
    def reduce(rows,keys):
        lists={}
        for q in rows:
            lists.setdefault(tuple(q[k]for k in keys),[]).append(q)
        out=[]
        for item,v in lists.items():
            assert len(v)==2 and {r["tag"]for r in v}==set(TAGS)
            out.append(dict(zip(keys,item,strict=True),parents=1024,
                 **{col:np.mean([float(r[col])for r in v])for col in list(v[0])[list(v[0]).index("parents")+1:]}))
        return out
    a=reduce(details,("wave","library","slot","amplitude"))
    b=reduce(upper,("wave","library","utility"))
    assert len(a)==63 and len(b)==27
    for row in a:
        if row["slot"]=="0":
            assert float(row["blocked_arm"])==0. and row["shared"]==1.
    for key,rows in (("slots",a),("potential",b),("runtime",checks)):
        export(R/f"feedback_{key}.csv",rows)
    write(FINAL,dict(source=source(),input=sha(PILOT),runs=checks,parents=1024,arms=sum(z["trajectories"]for z in checks)))
    print(len(a),len(b),flush=True)


def graph():
    keys=[]
    for k in TAGS:
        for name in WAVES:
            tag=k+"_"+name
            keys.append(tag)
            yield job(tag,["feedback_screen39.py","evaluate",k,name],paths(k,name),pool="gpu",sources=STATIC,
             inputs=[PILOT,d.LOCK,before.TRAINED,d.files(k)[2],before.files(k,"lead","early","truth")[1]])
    yield job("report",["feedback_screen39.py","report"],[FINAL,*[R/f"feedback_{s}.csv"for s in ("slots","potential","runtime")]],
               sources=STATIC,inputs=[PILOT],deps=keys)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        assert read(PILOT)["source"]==source()
        run("feedbackscreen",graph(),dict(cpu=1,gpu=1),reserve=26500,check="--check"in sys.argv)
    else:
        {"pilot":measure,"evaluate":evaluate,"report":report}[op](*sys.argv[2:])
