"""Fixed wall-clock and blocking handoff verification for P33."""
import argparse
import numpy as np
from p33_tables import receipt,put,sha,RES
from p33_gate_score import selections


def stats(phase,mode,name,x):
    v=np.ravel(x)
    assert np.isfinite(v).all() and v.min()>=0
    return dict(phase=phase,mode=mode,quantity=name,n=len(v),median=np.median(v),p95=np.quantile(v,.95),
                p99=np.quantile(v,.99),maximum=v.max(),over20=int((v>20).sum()))


def score(write=False):
    m,gate=receipt("gate");_,r=selections(m)
    use=gate["on"][2,0,:72]&(gate["scores"][2,0,:72]<r["cuts"][0])
    truth=gate["actions"][2,0,use.astype(int),np.arange(72)]
    metrics=[];host=[]
    for phase in ("busy","after"):
        rec,d=receipt(phase)
        assert rec["tag"]==phase and rec["source"]==sha(RES/"p33_gate.json")
        np.testing.assert_array_equal(d["choices"],truth)
        for mode in ("serial","async"):
            y=d[mode]
            assert y.shape==(72,10,4)
            np.testing.assert_allclose(y[:,:,0]+y[:,:,1],y[:,:,2],atol=1.e-9)
            for j,name in enumerate(("release_lag","execution","response","opened")):
                metrics.append(stats(phase,mode,name,y[:,:,j] if j<3 else y[:,0,j]))
            metrics.append(stats(phase,mode,"first_response",y[:,0,2]))
        f=d["handoffs"];assert f.shape==(71,3) and np.isin(f[:,0],[0,1]).all()
        metrics.append(stats(phase,"async","producer",f[:,1]))
        metrics.append(stats(phase,"async","received",f[:,2]))
        host.append(dict(phase=phase,epochs=72,ready=int(f[:,0].sum()),handoffs=len(f),over200=int((f[:,1]>200.).sum()),
              cold_compute=rec["first_compute_ms"],quota_periods=rec["quota"]["nr_periods"],
              throttled=rec["quota"]["nr_throttled"],kept=int(use.sum()),offered=int(gate["on"][2,0,:72].sum())))
    put("latency",metrics,write);put("clock",host,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
