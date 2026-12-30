"""Third, explicitly descriptive software-clock pass. Defer cyclic GC between episodes.
Do not modify other processes, quotas or priorities. Retain both earlier clocks in the report.
"""
import gc,os,sys,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import mx_kvlive as old
import mx_kvfast as optimized
from kv_fast import *
from mx_flow import Task,verify_graph,dep,result
from dataclasses import replace
GUARD_SRC=optimized.F_FILES+("mx_kvfast.py",DIR/"kvfast/summary/done.json")
def counters():
    stats=dict(v.split()for v in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    return np.array([int(stats[k])for k in ("nr_periods","nr_throttled","throttled_usec")],dtype=np.int64)
def clocked(out):
    m=load_control(["fuse"]);w=bundles();buf=[]
    enabled=gc.isenabled()
    assert enabled
    gc_times=[];group=[]
    old.episode(sw_sample(SEED_C,77),m,w,SEED_C,77,method="late")
    with installed(),ThreadPoolExecutor(1)as worker,ThreadPoolExecutor(optimized.FAST_POOL)as pool:
        worker.submit(int,0).result();list(pool.map(int,range(optimized.FAST_POOL)))
        for i in range(N_C):
            s=sw_sample(SEED_C,i)
            if i%old.BATCH==0:
                tick=perf_counter()
                gc.collect()
                gc_times.append((perf_counter()-tick)*1000.)
            begin=counters()
            try:
                gc.disable()
                z=old.episode(s,m,w,SEED_C,i,method="late",async_pair=(worker,pool))
            finally:
                gc.enable()
            group.append(counters()-begin)
            np.testing.assert_array_equal(z["ms"][:,0]>50.,z["mask"])
            buf.append(z);plant.robot.cache_clear()
            if (i+1)%old.BATCH==0:
                a=pack(buf);buf=[]
                save(out/("t%d.npz"%(i+1-old.BATCH)),**a)
                print(i+1,a["mask"].sum(),a["flags"][:,2:4].sum(0),a["flags"][:,5].max(),flush=True)
    assert gc.isenabled()==enabled
    g=np.stack(group)
    result(dict(n=N_C,seed=SEED_C,workers=optimized.FAST_POOL,passes=len(gc_times),
      median_gc_ms=float(np.median(gc_times)),max_gc_ms=max(gc_times),
      cgroup_periods=int(g[:,0].sum()),cgroup_throttled=int(g[:,1].sum()),
      episodes_observing_group_throttle=int((g[:,1]>0).sum())))
def comparison():
    def values(p):
        buf=[dict(np.load(p/f"t{i}.npz"))for i in range(0,N_C,old.BATCH)]
        return {k:np.concatenate([q[k]for q in buf])for k in ("mask","bank","cmd","y","flags")}
    current=values(dep("timed"));checks={}
    for tag in ("kvlive","kvfast"):
        original=values(verify(DIR/tag/"timed"))
        mask=current["mask"]|original["mask"]
        valid=~mask[:,:20].any(1)
        np.testing.assert_array_equal(current["bank"][valid],original["bank"][valid])
        same=~mask.any(1)&(current["flags"][:,2]==original["flags"][:,2])
        for k in ("cmd","y"):np.testing.assert_array_equal(current[k][same],original[k][same])
        checks[tag]=dict(unchanged_prefix=int(valid.sum()),plans=int(valid.sum())*9,identical=int(same.sum()))
    result(checks)
def plan():
    verify_graph("kvfast",True)
    origin=old.plan()
    tasks={k:replace(t,script="mx_kvguard.py",files=GUARD_SRC if k=="timed"else (),
                cpu=18 if k=="timed"else t.cpu)for k,t in origin.items()if k!="summary"}
    tasks["compare"]=Task("mx_kvguard.py",("compare",),("timed",))
    tasks["summary"]=Task("mx_kvguard.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="timed":clocked(out)
    elif key=="compare":comparison()
    elif key=="summary":old.close(out)
    else:old.rerun(int(key),out)
