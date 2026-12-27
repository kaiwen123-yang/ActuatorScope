"""Unbatched replay and wall time of an actual one-history driver. All teacher access stays here."""
from base39 import *
import time
from copy import copy
import torch as t
import controller39 as code
from prepare_choice39 import before,after,BEFORE,AFTER
from prepare_truth39 import paths as reference
from prepare_truth39 import charges,prefix,FINAL
from prepare_data39 import PILOT,TEST,KINDS,SPEC,CONDITIONS,ROOT,u
from controller39 import host,d,routing,pred,train
from jobs39 import run,job

D=host.ROOT/"records"
R=host.R
LOCK=R/"single_controller.json"
STATIC=[Path(q.__file__)for q in (code,host,d,routing,pred)]
WIDTH=32
TIME=20.


def source():
    return {**code.source(),**signed(__file__,*STATIC)}


def clock():
    return time.perf_counter_ns()*1.e-6


def history(bundle,v,cal,i):
    return code.SingleMotor(bundle,v["cmd"][i,:156],v["packet"][i,:156],{k:a[i:i+1]for k,a in cal.items()})


def open_task(subject,v,i):
    return subject.begin(v["cmd"][i,156:],v["packet"][i,156:],v["options"][i])


def pick(subject,sensor,task,arm):
    sample=copy(subject)
    sample.replies=[]
    observed=sensor[subject.route,arm]
    for j,y in enumerate(observed):
        cmd=sample.issue(160+j)
        assert cmd==d.ACTIONS[subject.route,j]
        sample.receive(160+j,cmd,y)
    t0=clock()
    decision=sample.cue(1 if task==0 else -1)
    elapsed=clock()-t0
    return sample,decision,elapsed


def follow(subject,scenario,world,state,noise,kind):
    # Consume only the chosen trajectory's sensor replies. No future reading is predicted for the true low level.
    x=state[None].copy()
    actions=[]
    wall=[]
    for j in range(20):
        prior=subject.last
        tick=168+j
        start=clock()
        command=subject.issue(tick)
        first=clock()-start
        actions.append(command)
        cmd=np.array([[command]])
        x,y,g,_=u.simulate(kind,scenario[world:world+1],cmd,x,np.array([prior]),tick,grid=True)
        packet=u.basic.ref.receive(y[:,0],noise[j][None])[0]
        later=clock()
        subject.receive(tick,command,packet)
        wall.append(first+clock()-later)
    assert subject.complete()
    return np.array(actions),np.array(wall)


def compare(p,q):
    return float(abs(p.astype("d")-q.astype("d")).max())


def run_group(k,bundles,extra_only=False,proposal=None):
    v=d.get(k)
    c=d.calibrated(k)
    plans=before(k)["arrival"]
    sensor=prefix(k,"early",False)
    second=after(k,"early")["arrival"]
    outcome=charges(k,"early")
    oc=d.get(k,True)
    truth=oc["z"][0]
    ids=u.assign(k)[::2]
    bank=pred.get(k,"arrival")
    rows=[]
    later=[]
    fixes=np.flatnonzero(plans["choice"][:,0]!=plans["choice"][:,1])
    sample=np.union1d(np.arange(WIDTH),fixes)
    if extra_only:
        sample=sample[:2]
    for count,i in enumerate(sample):
        seed=int(ids[i])
        bundle=bundles[seed]
        t0=clock()
        actor=history(bundle,v,c,i)
        elapsed=clock()-t0
        t1=clock()
        if proposal is None:
            output=open_task(actor,v,i)
        else:
            output=proposal(actor,v,i)
        duration=clock()-t1
        reference_plan=int(plans["choice"][i,0])
        same=reference_plan==actor.route
        q=actor.physical
        metadata=dict(group=k,driver=KINDS[k],parent=i,seed=seed,primary=int(i<WIDTH),
             intervention=int(i in fixes),choice=actor.route,batch=reference_plan)
        summary=dict(**metadata,changed=int(not same),prime=elapsed,first=duration,late=int(duration>TIME),
                     current=compare(bank["current"][i],q["current"][0]),arrival_rad=compare(
                      bank["end"][i,...,2],q["end"][0,...,2]),
                     q_rad=compare(bank["final"][i,...,0],q["final"][0,...,0]),
                     tau_Nm=compare(bank["final"][i,...,1],q["final"][0,...,1]),
                     current_A=compare(bank["final"][i,...,2],q["final"][0,...,2]),
                     premium=output["predicted_extra_mrad"],old_premium=plans["benefit"][i])
        rows.append(summary)
        for arm in range(2):
            for task in range(2):
                copy0,decision,budget=pick(actor,sensor["sensor"][i],task,arm)
                p=actor.route
                c0=copy0.choice
                cached=int(second["selected"][i,p,task,arm])
                full=int(second["selected"][i,reference_plan,task,arm])
                actuated,cost=follow(copy0,truth[i],arm,sensor["end"][i,p,arm],oc["noise"][i,8:],KINDS[k])
                baseline=outcome["command"][i,p,task,arm,c0]
                difference=compare(actuated,baseline)
                assert difference<1.e-7
                branch=bank["final"][i,p,task,:,c0]
                prob=second["mass"][i,p,arm]
                projection=(1.-prob)*branch[0]+prob*branch[1]
                ref=decision["forecast"]
                def measure(path,action):
                    prices=outcome["price"][i,:,task,arm]
                    delta=prices[path,action]-prices[0,0]
                    bad=(delta[1:]>1.e-7).any()
                    return np.array([0. if bad else -delta[0],-delta[0],float(bad),float(delta[0]>1.e-7)])
                actual=measure(p,c0)
                original=measure(reference_plan,full)
                # The entire menu was priced before the cue. A late prefix falls back to the zero preparation.
                # No later observations are borrowed here. Use the batch reference at that prefix as a timing-only
                # diagnostic, explicitly separate from the single-instance rollout above.
                exposed=p if duration<=TIME else 0
                held=int(second["selected"][i,exposed,task,arm])
                for_time=measure(exposed,held if budget+max(0.,duration-160.)<=TIME else 0)
                metrics={}
                for name,record in (("act",actual),("reference",original),("timing_proxy",for_time)):
                    for j,field in enumerate(("qualified","gain","bad","harm")):
                        metrics[name+"_"+field]=record[j]
                later.append(dict(**metadata,arm=arm,task=task,second=budget,late=int(budget>TIME),
                      selected=c0,expected=cached,full_reference=full,changed=int(c0!=cached),
                      whole_changed=int(not same or c0!=full),different_u=difference,
                      different_mass=abs(prob-copy0.mass),different_q=compare(ref[:,0],projection[:,0]),
                      different_tau=compare(ref[:,1],projection[:,1]),different_i=compare(ref[:,2],projection[:,2]),
                      low_mean=float(cost.mean()),low_max=float(cost.max()),**metrics))
        if count%16==0:
            print(k,count,round(duration,4),round(budget,4),same,flush=True)
    return rows,later


def load_all():
    sets={s:code.Bundle(s)for s in SEEDS}
    # All measured decisions come after an identical warm call, not module initialization.
    v=d.get(PILOT)
    c=d.calibrated(PILOT)
    for s,b in sets.items():
        q=history(b,v,c,0)
        open_task(q,v,0)
        pick(q,prefix(PILOT,"early")[0],0,0)
    return sets


def summarize(rows,later):
    first=[r for r in rows if int(r["primary"])]
    suffix=[r for r in later if int(r["primary"])]
    assert len(first)==256 and len(suffix)==1024
    result=[]
    for group,measure in ((first,"first"),(first,"prime"),(suffix,"second"),(suffix,"low_mean"),(suffix,"low_max")):
        v=np.array([float(x[measure])for x in group])
        result.append(dict(stage=measure,rows=len(v),median_ms=np.median(v),p95_ms=np.quantile(v,.95),
                   p99_ms=np.quantile(v,.99),maximum_ms=v.max(),over20ms=int((v>20.).sum())))
    info=dict(subjects=len(rows),cases=len(later),interventions=sum(int(q["intervention"])for q in rows))
    for mode,a,b in (("primary",first,suffix),("all",rows,later)):
        z=dict(initial_diff=sum(int(x["changed"])for x in a),after_diff=sum(int(x["changed"])for x in b),
                 whole_diff=sum(int(x["whole_changed"])for x in b))
        for entries,fields in ((a,("arrival_rad","q_rad","tau_Nm","current_A")),
                (b,("different_mass","different_u","different_q","different_tau","different_i"))):
            for field in fields:
                z[field]=max(float(x[field])for x in entries)
        for algorithm in ("act","reference","timing_proxy"):
            keys=[algorithm+"_"+x for x in ("qualified","gain","bad","harm")]
            z[algorithm]=[np.mean([float(x[key]) for x in b]) for key in keys]
        info[mode]=z
    return result,info


def benchmark():
    groups=[]
    outcomes=[]
    bundles=load_all()
    for k in TEST:
        a,b=run_group(k,bundles)
        groups+=a
        outcomes+=b
    rows,info=summarize(groups,outcomes)
    export(R/"single_timing.csv",rows)
    export(R/"single_initial.csv",groups)
    export(R/"single_cue.csv",outcomes)
    write(LOCK,dict(source=source(),prior=sha(BEFORE),second=sha(AFTER),actual=sha(FINAL),metrics=info))
    print(info,flush=True)


def test():
    bundles=load_all()
    a,b=run_group(TEST[0],bundles,True)
    print(a[0],b[0],flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="test":
        test()
    elif cmd=="run":
        benchmark()
    else:
        paths=[R/f"single_{k}.csv"for k in ("initial","cue","timing")]
        tasks=[job("stream",["controller_check39.py","run"],[LOCK,*paths],
            inputs=[BEFORE,AFTER,FINAL,code.READY,R/"host_motor_check.json"],sources=STATIC)]
        run("singletime",tasks,dict(cpu=1,gpu=1),check="--check"in sys.argv)
