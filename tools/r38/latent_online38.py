"""Per-packet CPU wall time on one simulated actuator. Never drives a device."""
import sys,time,os
import numpy as np
import torch as t
from core38 import D,SEEDS,read,sha,write,save,load,signed,checked
from latent_cpu_check38 import version
from latent_cpu38 import CTRL,construct,weights,profiles
import latent_planner38 as planner
from firmware38 import X,begin,assignment,advance
from firmware_control38 import rows,token
from firmware_predict38 import SIG
from closed38 import costs,EPS,COST_NAMES,export
from after38 import wait_stage

CASES=(("xf_regular","base"),("xf_regular","both"),("xf_future","base"),("xf_future","both"))
COUNT=64
THREADS=2
REQUEST=(0,4,8,12)


def clock(previous,tick,elapsed,compute,lag):
    # A single worker. Work remaining after a missed delivery still uses processor time.
    time0=tick*20.
    done=max(previous,time0)+elapsed+compute
    return done,done<=time0+lag*20.


def run_one(profile,row,v,h,initial,lag,heads,guard):
    model=initial
    u=np.asarray([v["cmd"][row,-1]])
    packet=v["packet"][row:row+1,-1]
    history={k:a[row:row+1] for k,a in h.items()}
    target={"ref":v["ref"][row:row+1]}
    step=(history["x"],u,packet)
    trace=[]
    elapsed=[]
    raw=[]
    roll=[]
    prev=np.zeros(20,"f")
    busy=0.
    at=time.perf_counter
    for tick in range(20):
        time0=20.*tick
        skip=tick in REQUEST and busy>time0 and guard
        start=at()
        model.absorb(u[0],packet[0])
        consumed=(at()-start)*1000.
        solve=0.
        idx=-1
        permit=False
        if tick in REQUEST and not skip:
            start=at()
            command,idx=model.solve(target["ref"][0,tick:20],prev[tick:],lag,heads)
            solve=(at()-start)*1000.
            np.testing.assert_array_equal(command[:lag],prev[tick:tick+lag])
            done,permit=clock(busy,tick,consumed,solve,lag)
            if not guard or permit:
                prev[tick:]=command
        else:
            done,_=clock(busy,tick,consumed,0.,lag)
        if tick in REQUEST:
            elapsed.append((tick,consumed,solve,max(0.,busy-time0),idx,
                            float(skip),float(not permit and not skip),float(not guard or permit)))
            roll.append(prev.copy())
        raw.append(consumed)
        busy=done if guard else 0.
        # Only the command selected above can produce the next measurement.
        a,sense,step=advance(profile,target,history,tick,prev[None,tick:tick+1],step)
        packet=sense[:,0]
        u=a[:,0,0]
        trace.append(a[0,0])
    return dict(trace=np.stack(trace),times=np.array(elapsed),updates=np.array(raw),plans=np.stack(roll))


def binary(lag,times):
    return (times[:,:,5]+times[:,:,6]>0) if times.ndim==3 else (times[:,5]+times[:,6]>0)


def probe(nets,heads):
    assert clock(0.,0,.5,19.5,1)==(20.,True)
    assert not clock(0.,0,.5,19.51,1)[1]
    assert clock(78.,2,3.,4.,4)==(85.,True)
    v=planner.old.visible("pilot_shift",8)
    h={k:a[:8]for k,a in checked("pilot_shift","teacher",("x","z","noise","past")).items()}
    for k in range(2):
        for lag in (1,4):
            dev,_=construct(nets[6101],v,k,THREADS)
            trial=run_one("base",k,v,h,dev,lag,heads,False)
            seq=advance("base",v,h,0,np.repeat(trial["plans"][-1:,:],8,0),begin(v,h))[0]
            np.testing.assert_array_equal(trial["trace"],seq[k])
    print("pilot complete",flush=True)


def compute(tag,profile,lag,nets,heads,stamp):
    p=CTRL/f"{tag}_{profile}_{lag}.npz"
    if p.with_suffix(".json").exists():
        m=read(p.with_suffix(".json"))
        assert m["version"]==stamp and m["sha"]==sha(p)
        return
    v,h=rows(tag,profile)
    output=[]
    start=time.perf_counter()
    for row in range(2*COUNT):
        seed=assignment(tag)[row//2]
        group={}
        for guard in (False,True):
            tic=time.perf_counter()
            a,_=construct(nets[int(seed)],v,row,THREADS)
            preflight=(time.perf_counter()-tic)*1.e3
            d=run_one(profile,row,v,h,a,lag,heads,guard)
            d["warm_ms"]=preflight
            group[guard]=d
        if not binary(lag,group[True]["times"]).any():
            np.testing.assert_array_equal(group[False]["trace"],group[True]["trace"])
        output.append({k:np.stack([group[flag][k] for flag in (False,True)])for k in d})
        if row%32==31:
            print(tag,profile,lag,row+1,round(time.perf_counter()-start,1),flush=True)
    result={k:np.stack([d[k]for d in output]) for k in output[0]}
    save(p,**result)
    write(p.with_suffix(".json"),dict(version=stamp,sha=sha(p),parents=COUNT,lag=lag,
          seconds=time.perf_counter()-start))


def metrics(y,dev):
    delta=y-dev
    delta[:,0]*=-1.
    gain=delta[:,0].reshape(-1,2).mean(1)
    bad=(delta[:,1:]>EPS).any(1)
    return dict(base_mrad=dev[:,0].mean(),mean_mrad=y[:,0].mean(),gain_mrad=gain.mean(),
            eligible_mrad=np.where(bad,0.,delta[:,0]).mean(),burden_parents=int(bad.reshape(-1,2).any(1).sum()),
            harm_parents=int((delta[:,0]< -EPS).reshape(-1,2).any(1).sum()),
            worst_mrad=gain.min(),tail_mrad=np.sort(gain)[:int(np.ceil(len(gain)*.05))].mean(),
            **dict(zip(COST_NAMES[1:],delta[:,1:].mean(0))))


def report(stamp):
    summary=[]
    byrequest=[]
    difference=[]
    rows_seen=0
    for tag,kind in CASES:
        v,h=rows(tag,kind)
        take=slice(0,2*COUNT)
        v={k:a[take]for k,a in v.items()}
        h={k:a[take]for k,a in h.items()}
        dev=advance(kind,v,h,0,np.zeros((COUNT*2,20)),begin(v,h))[0]
        for lag in (1,4):
            f=CTRL/f"{tag}_{kind}_{lag}.npz"
            m=read(f.with_suffix(".json"))
            assert m["sha"]==sha(f) and stamp==m["version"]
            a=load(f)
            raw=token(tag,kind,lag)
            assert sha(raw)==read(raw.with_suffix(".json"))["sha"]
            gpu=load(raw)
            gpu_trace=gpu["trace"][0,take]
            trace=a["trace"]
            pricing=costs(np.concatenate((dev[:,None],gpu_trace[:,None],trace),1),
                          v["ref"][:,:20].astype("d"),h["past"])
            batch_choices=gpu["decision"][0,take,:,0]
            rel=abs(trace[:,0,:,0]-gpu_trace[:,:,0])
            difference.append(dict(group=tag,profile=kind,lag=lag,parents=COUNT,requests=COUNT*8,
               option_mismatch=int((batch_choices!=a["times"][:,0,:,4]).sum()),
               max_command_difference_rad=rel.max(),command_above_1urad=int((rel>1.e-6).any(1).sum()),
               max_tracking_gap_mrad=abs(pricing[:,1,0]-pricing[:,2,0]).max(),
               gpu_mean_mrad=pricing[:,1,0].mean(),cpu_mean_mrad=pricing[:,2,0].mean()))
            for j,label in enumerate(("nominal","measured")):
                times=a["times"][:,j]
                updates=a["updates"][:,j]
                run=trace[:,j]
                raw_plan=a["plans"][:,j,-1]
                replay=advance(kind,v,h,0,raw_plan,begin(v,h))[0]
                np.testing.assert_array_equal(replay,run)
                rows_seen+=len(run)
                active=(abs(run[:,:,0]-dev[:,:,0])>EPS).any(1).reshape(-1,2).any(1)
                bad=(pricing[:,j+2,1:]-pricing[:,0,1:]>EPS).any(1).reshape(-1,2).any(1)
                subject=dict(group=tag,profile=kind,lag=lag,setting=label)
                summary.append(dict(**subject,parents=COUNT,histories=2*COUNT,requests=times.size//8,
                   selected=int((times[:,:,4]>0).sum()),skipped=int(times[:,:,5].sum()),
                   late=int(times[:,:,6].sum()),delivered=int(times[:,:,7].sum()),
                   trigger_parents=int(active.sum()),bad_active=int((bad&active).sum()),
                   changed_episodes=int((abs(run[:,:,0]-trace[:,0,:,0])>EPS).any(1).sum()),
                   init_median_ms=np.median(a["warm_ms"][:,j]),all_updates_p95=np.percentile(updates,95),
                   **metrics(pricing[:,j+2],pricing[:,0])))
                for cut in (-1,0,1,2,3):
                    m0=times.reshape(-1,8)if cut<0 else times[:,cut]
                    solve=m0[m0[:,5]==0]
                    total=solve[:,1:4].sum(1)
                    p50,p95,p99,top=np.percentile(total,[50,95,99,100])
                    byrequest.append(dict(**subject,tick="all"if cut<0 else int(cut*4),total=len(m0),
                        invoked=len(solve),median_observe_ms=np.median(solve[:,1]),
                        median_solve_ms=np.median(solve[:,2]),median_ms=p50,p95_ms=p95,p99_ms=p99,
                        max_ms=top,above20=int((total>20).sum()),above80=int((total>80).sum())))
    assert rows_seen==2048
    for name,d in (("online_summary",summary),("online_time",byrequest),("online_match",difference)):
        export(CTRL/(name+".csv"),d)
    write(CTRL/"run.json",dict(version=stamp,executions=rows_seen,requested=rows_seen*4,initial_packets=159,
          summaries={k:sha(CTRL/(k+".csv"))for k in ("online_summary","online_time","online_match")}))
    print("verified",rows_seen,flush=True)


def main():
    if sys.argv[1:]==["pilot"]:
        nets,heads=weights()
        probe(nets,heads)
        return
    stamp=dict(code=sha(__file__),cpu=version(),threads=THREADS,forecast=sha(SIG),rules=profiles())
    assert read(CTRL/"interface.json")["version"]==stamp["cpu"]
    nets,heads=weights()
    probe(nets,heads)
    for tag,kind in CASES:
        for lag in (1,4):
            compute(tag,kind,lag,nets,heads,stamp)
    if sys.argv[1:]==["after"]:
        wait_stage("xretry")
    report(stamp)


if __name__=="__main__":
    if sys.argv[1:]==["after"]:
        # The original forecast files must have been sealed before the test begins.
        while not SIG.exists():
            if (D/"state/xretry.rc").exists():
                raise RuntimeError("unavailable immutable prediction lock")
            time.sleep(15)
    main()
