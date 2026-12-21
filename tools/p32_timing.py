"""Measure split inference and timing under a common fixed AK60 arrival pattern."""
from pathlib import Path
import time,json,argparse,os
import numpy as np
from p32_engine import native,execute,inputs,rules,recheck,clocks,configure,read
from p32_belief import get,scenario,store_json
from p32_split import Fast,Handoff,CODE,digest,PERIODS
from p31_latency import counters
from p26_score import RES

SIGN={**CODE,Path(__file__).name:digest(Path(__file__))}
N=72


def tasks(v,b,h,vals,pol):
    src=clocks(b,h)
    y,a,base=execute(v,h,[q[:N] for q in vals],pol,src)
    tr=recheck(v/"roots/nominal/dense",[q[:N] for q in vals],h,a,y)
    p=np.take_along_axis(tr,src.clip(0)[:,:,None],axis=1)
    unit=.0002908882086657216
    obs=np.stack([np.rint(p[:,:,0]/unit)*unit,np.rint(p[:,:,2]*100.)*.01],2)
    obs[src==-1]=0.
    return src,obs,a,base


def admission(pool,key,snaps,i,wait=True):
    result=pool.take(key,wait)
    if result is None:return None
    state,work,lag=result
    for x,y in zip(state,snaps[i]):np.testing.assert_allclose(x,y,atol=2e-6,rtol=2e-6)
    return state,work,lag


def check(pool,v,rx,pol,vals,snaps):
    key=pool.submit(0,rx[0])
    for bad in [(1,*key[1:]),(0,"wrong",key[2])]:
        try:pool.take(bad)
        except ValueError:pass
        else:raise AssertionError("wrong version accepted")
    snapshot=admission(pool,key,snaps,0)[0]
    try:pool.submit(0,rx[0])
    except ValueError:pass
    else:raise AssertionError("duplicate epoch")
    for h in PERIODS:
        with Fast(v,h,snapshot,vals[3][0],pol) as q:
            for tick in (0,-.5,200):
                try:q.step(tick)
                except ValueError:pass
                else:raise AssertionError("source")
            q.step();q.step(14,.01,.25);assert q.out[2]==1.
            q.step(14,.01,.25);assert q.out[2]==0.
    print("PASS stale, duplicate and version tests")


def run(pool,epoch,v,h,rx,snaps,pol,vals,task,overlap):
    src,obs,expected,base=task
    clock=[];slow=[];choices=[]
    active=snaps[0]
    if overlap:
        key=pool.submit(epoch,rx[0]);active=admission(pool,key,snaps,0)[0]
    for i in range(N):
        if not overlap:active=snaps[i]
        k=(i+1)%N
        begin=time.perf_counter_ns()
        with Fast(v,h,active,vals[3][i],pol) as fast:
            opened=time.perf_counter_ns()
            start=opened
            if overlap:key=pool.submit(epoch+i+1,rx[k])
            log=[];actions=[]
            for j,tick in enumerate(src[i]):
                planned=start+int(1e6*h)*j
                dt=planned-time.perf_counter_ns()
                if dt>0:time.sleep(dt*1.e-9)
                t0=time.perf_counter_ns()
                action=fast.step(tick,*obs[i,j])
                t1=time.perf_counter_ns()
                log.append([(t0-planned)*1e-6,(t1-t0)*1e-6,(t1-planned)*1e-6,(opened-begin)*1e-6])
                actions.append(action)
                assert action==expected[i,j] and fast.out[1]==base[i,j],(h,i,j,action,expected[i,j])
                assert bool(fast.out[2])==(tick>(src[i,j-1] if j else -1))
            remain=start+200000000-time.perf_counter_ns()
            if remain>0:time.sleep(remain*1.e-9)
            if overlap:
                probe=time.perf_counter_ns()
                result=admission(pool,key,snaps,k,False)
                ready=result is not None
                if not ready:result=admission(pool,key,snaps,k,True)
                active,work,finish=result
                slow.append([work,finish,ready,(probe-start)*1e-6,(time.perf_counter_ns()-probe)*1e-6])
        clock.append(log);choices.append(actions)
    times=np.array(clock)
    print("PASS paced",h,int(overlap),"p50 p99 max",np.quantile(times[:,:,2],[.5,.99,1]),
           "over",int((times[:,:,2]>h).sum()),flush=True)
    return times,np.array(slow),np.asarray(choices,dtype="u1")


def main(x,d,b,c,u,v):
    configure(5101)
    raw=read(v,"nominal",0)
    z=get(v,"nominal",0)
    vals=inputs(scenario(raw,z,2,0),0)
    pol=rules(u,v,0)["whole"]
    f=v/"roots/nominal/dense/fresh/batch_0000.npz"
    assert digest(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
    with np.load(f,allow_pickle=False) as data:rx=data["rx"][:N]
    snaps=[tuple(q[i] for q in vals[:3]) for i in range(N)]
    for h in PERIODS:native(v,h)
    tasks0={h:tasks(v,b,h,vals,pol) for h in PERIODS}
    stats={};start=counters()
    with Handoff(x,d,b,c,v) as pool:
        check(pool,v,rx,pol,vals,snaps)
        serial=[]
        for i in range(16):
            t=time.perf_counter_ns()
            state,work,lag=admission(pool,pool.submit(i+1,rx[i]),snaps,i)
            with Fast(v,17,state,vals[3][i],pol) as fast:assert fast.step()==tasks0[17][2][i,0]
            serial.append([work,lag,(time.perf_counter_ns()-t)*1e-6])
        stats["serial"]=np.asarray(serial)
        for h in PERIODS:
            results=[]
            for overlap in (False,True):
                t,slow,ids=run(pool,h*100,v,h,rx,snaps,pol,vals,tasks0[h],overlap)
                results.append(t)
                if overlap:stats[f"slow{h}"]=slow
            stats[f"paced{h}"]=np.stack(results)
            stats[f"ids{h}"]=ids
            stats[f"src{h}"]=tasks0[h][0]
    end=counters()
    f=v/"export/p32_timing.npz";assert not f.exists()
    np.savez_compressed(f,**stats)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),code=SIGN,hardware=False,n=N,seed=5101,load="nominal",
               rule="joint_whole",before_after={k:end[k]-start[k] for k in start},nice=os.nice(0),
               inputs={k:digest(RES/f"p32_{k}.json") for k in ("world","fork")}))
    print("PASS timings and handoffs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","u","v"):p.add_argument(k,type=Path)
    a=p.parse_args();main(a.x,a.d,a.b,a.c,a.u,a.v)
