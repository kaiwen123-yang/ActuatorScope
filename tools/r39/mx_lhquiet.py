"""Scheduled isolation audit of the identical dense program. No changes to global CPU or process policy."""
import mx_lhdense as run
from lh_dense import *
import os,sys,json,resource,time,gc
from pathlib import Path
from dataclasses import replace
from mx_flow import Task,dep,result,summary
from scipy.stats import t as student
Q_FILES=DENSE_FILES+("mx_lhdense.py",DIR/"lhdense/summary/done.json",DIR/"lhstress/summary/done.json")
def group_stat():
    stat=dict(line.split()for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    return np.array([int(stat[k])for k in ("usage_usec","nr_periods","nr_throttled","throttled_usec")],dtype=np.int64)
def measure(out):
    # Outer instrumentation only. All calls inside each control episode are unchanged.
    original=run.episode;records=[];events=[]
    def hook(op,summary):
        events.append((op,summary["generation"],time.perf_counter()))
    def wrapper(*a,**kw):
        if "async_pair"not in kw:return original(*a,**kw)
        stat=group_stat();wall=time.perf_counter();thread=time.thread_time();process=time.process_time()
        usage=resource.getrusage(resource.RUSAGE_THREAD)
        events.clear();z=original(*a,**kw)
        thread=time.thread_time()-thread;process=time.process_time()-process;wall=time.perf_counter()-wall
        taken=group_stat()-stat;current=resource.getrusage(resource.RUSAGE_THREAD)
        cnt=sum(k=="start"for k,_,stamp in events)
        duration=sum(max(0.,b[-1]-a0[-1])for a0,b in zip(events,events[1:])if a0[0]=="start"and b[0]=="stop")
        records.append(np.array([wall,thread,process,*taken,current.ru_nivcsw-usage.ru_nivcsw,
                       current.ru_nvcsw-usage.ru_nvcsw,cnt,duration]))
        return z
    gc.callbacks.append(hook);run.episode=wrapper
    try:run.clocked(out)
    finally:
        gc.callbacks.remove(hook);run.episode=original
    assert len(records)==N_C
    save(out/"resource.npz",obs=np.stack(records))
def compare(out):
    def load(root):
        z=[dict(np.load(root/f"t{i}.npz"))for i in range(0,N_C,run.BATCH)]
        return {k:np.concatenate([v[k]for v in z])for k in ("mask","cmd","bank","y","flags","ms")}
    a=load(verify(DIR/"lhdense/timed"));b=load(dep("timed"))
    pre=~(a["mask"]|b["mask"])[:,:20].any(1)
    np.testing.assert_array_equal(a["bank"][pre],b["bank"][pre])
    both=~(a["mask"]|b["mask"]).any(1)&(a["flags"][:,2]==b["flags"][:,2])
    for key in ("cmd","y"):np.testing.assert_array_equal(a[key][both],b[key][both])
    use=np.load(dep("timed")/"resource.npz")["obs"]
    d=b["flags"][:,5]-a["flags"][:,5]
    old,new=a["flags"][:,3]>0,b["flags"][:,3]>0
    stats=[]
    for name,values in (("episode_wall_s",use[:,0]),("main_cpu_s",use[:,1]),("process_cpu_s",use[:,2]),
               ("group_cpu_cores",use[:,3]*1.e-6/use[:,0]),("main_involuntary_switches",use[:,7]),
               ("gc_count",use[:,9]),("gc_s",use[:,10]),("plan_difference_ms",d)):
        stats.append(dict(item=name,n=len(values),mean=values.mean(),median=np.median(values),
            p95=np.quantile(values,.95),maximum=values.max()))
    export(out/"resources.csv",stats)
    result(dict(paired=N_C,same_banks=int(pre.sum()),identical=int(both.sum()),faster=int((d<0.).sum()),
          regained=int((~old&new).sum()),lost=int((old&~new).sum()),episodes_throttled=int((use[:,5]>0).sum()),
          late_and_throttled=int(((use[:,5]>0)&b["mask"].any(1)).sum()),periods=int(use[:,4].sum()),
          throttled=int(use[:,5].sum())))
def plan():
    for k in ("lhdense","lhstress"):verify_graph(k,True)
    active=[p.parent.name for p in DIR.glob("lh*/state.json")if summary(p.parent)["state"]=="active"]
    if active:raise RuntimeError(active)
    return {k:replace(t,script="mx_lhquiet.py",files=Q_FILES if k=="timed"else ())for k,t in run.plan().items()}
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    with dense_link():
        if key=="timed":measure(out)
        elif key=="compare":compare(out)
        elif key=="summary":run.close(out)
        else:run.rerun(int(key),out)
