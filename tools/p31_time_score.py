"""Timing distributions. Wall deadlines include scheduling; thread CPU is a separate diagnostic."""
from pathlib import Path
import argparse,json
import numpy as np
from p31_fork_score import receipt,sha,RES,put


def stats(phase,name,v,cpu=None):
    x=np.ravel(v)
    assert np.isfinite(x).all() and x.min()>=0.
    result=dict(phase=phase,test=name,n=len(x),mean_ms=x.mean(),p50_ms=np.median(x),
                p95_ms=np.quantile(x,.95),p99_ms=np.quantile(x,.99),max_ms=x.max(),
                late17=int((x>17.).sum()),fraction17=(x>17.).mean(),late20=int((x>20.).sum()))
    for key,p in (("cpu50_ms",.5),("cpu99_ms",.99)):
        result[key]="" if cpu is None else np.quantile(cpu,p)
    return result


def score(write=False):
    rows=[];env=[];pieces=[]
    for phase in ("concurrent","after"):
        m,z=receipt(phase)
        assert m["phase"]==phase and m["root"]==31122101 and m["seed"]==5101
        assert m["env"]["cgroup"]["nr_periods"]>0
        for k in ("full_p30","init_p31","base","risk"):
            a=z[k]
            if k in ("base","risk"):
                assert a.shape==(256,12,2)
                native=z[k+"_native"]
                assert native.shape==(256,12)
                rows.append(stats(phase,k+"_native",native))
                rows.append(stats(phase,k+"_first",a[:,0,0],a[:,0,1]))
                rows.append(stats(phase,k+"_subsequent",a[:,1:,0],a[:,1:,1]))
            else:assert a.shape==(128,2)
            rows.append(stats(phase,k,a[...,0],a[...,1]))
        env.append(dict(phase=phase,cpu=m["env"]["cpu_model"],quota=m["env"]["quota"],nice=m["env"]["nice"],
             load_start=m["env"]["load_start"][0],load_end=m["env"]["load_end"][0],
             periods=m["env"]["cgroup"]["nr_periods"],throttled=m["env"]["cgroup"]["nr_throttled"]))
    prev=None
    for phase in ("busy","post"):
        m,z=receipt(phase)
        t=z["timing"]
        assert m["phase"]==phase and t.shape==(72,12,3) and z["fresh"].shape==(72,12) and z["picks"].max()<7
        np.testing.assert_allclose(t[:,:,0]+t[:,:,1],t[:,:,2],atol=1.e-10)
        if prev is not None:
            for k in ("fresh","picks"):np.testing.assert_array_equal(prev[k],z[k])
        prev=z
        for j,k in enumerate(("release_lag","execution","response")):
            rows.append(stats(phase,k,t[:,:,j]))
        rows.append(stats(phase,"response_after_start",t[:,1:,2]))
    m,z=receipt("profile")
    v=z["durations"]
    assert v.shape==(64,8,2) and np.isfinite(v).all() and v.min()>=0.
    for i,name in enumerate(m["names"]):
        pieces.append(dict(**stats("profile",name,v[:,i,0],v[:,i,1]),
                    total_cpu_share=v[:,i,1].sum()/v[:,:,1].sum()))
    put("timing",rows,write);put("timing_host",env,write);put("timing_components",pieces,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--write",action="store_true")
    score(cli.parse_args().write)
