"""Verify single-instance timings across the same requests. No device transmission."""
import csv
import numpy as np
from core38 import D,DOC,ROOT,read,sha,load,write
from training_report38 import emit

P=D/"control/stream"


def main():
    partial,receipt=[],{}
    for token in ("busy","post","repeat"):
        with (P/f"gpu_{token}.csv").open() as f:
            data=list(csv.DictReader(f))
        assert len(data)==4
        for row in data:
            name=row["method"]
            p=P/f"gpu_{token}_{name}.npz"
            m=read(p.with_suffix(".json"))
            assert m["sha"]==sha(p) and m["method"]==name
            assert all(sha(ROOT/k)==v for k,v in m["source"].items())
            v=load(p)["queries"]
            ref=load(P/f"clock_{name}.npz")["times"]
            assert v.shape==(48,4,6) and np.isfinite(v).all()
            np.testing.assert_array_equal(ref[...,:2],v[...,[0,3]])
            np.testing.assert_array_equal(v[...,3],v[...,4])
            assert (v[...,5]==0.).all() and (v[:,0,2]==0.).all()
            np.testing.assert_allclose(np.percentile(v[...,1],[50,95,100]),
                       [float(row[k]) for k in ("median_ms","p95_ms","max_ms")])
            for tick in (None,0,4,8,12):
                obs=v[v[:,:,0]==tick] if tick is not None else v.reshape(-1,6)
                latency=obs[:,1]+obs[:,2]
                partial.append(dict(stage=token,model=name,request="all" if tick is None else tick,
                   requests=len(obs),previous_assimilation_median_ms=np.median(obs[:,2]),
                   solver_median_ms=np.median(obs[:,1]),sum_median_ms=np.median(latency),
                   sum_p95_ms=np.percentile(latency,95),sum_max_ms=latency.max(),
                   sum_above20=int((latency>20).sum()),sum_above80=int((latency>80).sum())))
            receipt[name+"_"+token]=m["sha"]
        if token!="busy":
            emit("gpu_"+token,data)
    emit("gpu_total",partial)
    raw=np.loadtxt(P/"load_repeat.csv",delimiter=",",usecols=[1,2])
    write(DOC/"gpu_check.json",dict(sha256=receipt,samples=len(raw),
            repeat_percentiles=[0,50,95,100],aggregate_mib_utilization_pct=np.percentile(raw,[0,50,95,100],axis=0).tolist(),
            comparisons=192*len(receipt),mixed_clocks="sum of separately timed operations, initial fit excluded"))
    print("verified",192*len(receipt),len(raw))


if __name__=="__main__":
    main()
