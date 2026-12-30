"""Repeat the 72 paced trials with a cached nominal preview and 16 planner workers.
Verification calls the original independent serial bank and time mask on both densities.
"""
from kv_fast import *
import mx_kvlive as source
from mx_flow import Task,result,dep,verify_graph
from dataclasses import replace
from pathlib import Path
import sys,os
F_FILES=kv_live.LIVE_FILES+("mx_kvlive.py","kv_fast.py",DIR/"kvlive/summary/done.json")
FAST_POOL=16

def compare():
    def read(path):
        values=[dict(np.load(path/f"t{i}.npz"))for i in range(0,N_C,source.BATCH)]
        return {k:np.concatenate([z[k]for z in values])for k in ("bank","mask","flags","cmd","y")}
    slow=read(verify(DIR/"kvlive/timed"));fast=read(dep("timed"))
    pre=~(slow["mask"][:,:20]|fast["mask"][:,:20]).any(1)
    np.testing.assert_array_equal(slow["bank"][pre],fast["bank"][pre])
    common=~(slow["mask"]|fast["mask"]).any(1)&(slow["flags"][:,2]==fast["flags"][:,2])
    for k in ("cmd","y"):np.testing.assert_array_equal(slow[k][common],fast[k][common])
    diff=fast["flags"][:,5]-slow["flags"][:,5]
    a,b=slow["flags"][:,3]>0,fast["flags"][:,3]>0
    result(dict(n=len(diff),same_pre=int(pre.sum()),plans=int(9*pre.sum()),identical=int(common.sum()),
        regained=int((~a&b).sum()),lost=int((a&~b).sum()),faster=int((diff<0).sum()),
        median_ms=float(np.median(diff)),average_ms=float(diff.mean())))
def plan():
    verify_graph("kvlive",True)
    original=source.plan()
    jobs={k:replace(t,script="mx_kvfast.py",files=F_FILES if k=="timed"else (),
         cpu=FAST_POOL+2 if k=="timed"else t.cpu)for k,t in original.items()if k!="summary"}
    jobs["compare"]=Task("mx_kvfast.py",("compare",),("timed",))
    jobs["summary"]=Task("mx_kvfast.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="timed":
        # Keep the untimed warmup on the original algorithm, as it has no executor.
        source.POOL=FAST_POOL
        serial=kv_live.bank
        def dispatch(packet,kernel,rate,pool=None):
            return fastbank(packet,kernel,rate,pool)if pool is not None else serial(packet,kernel,rate)
        with installed():
            kv_live.bank=dispatch
            source.clocked(out)
    elif key=="compare":compare()
    elif key=="summary":source.close(out)
    else:source.rerun(int(key),out)
