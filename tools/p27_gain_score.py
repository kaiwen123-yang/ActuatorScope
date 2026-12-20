"""Check a finite perturbation diagnostic against the frozen P26 crossed experiment."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import spearmanr
from p26_score import ROOT,RES,sha
from p21_score import check_code
from p27_cross_score import put


def check(write):
    for key in ("gain","cross"):
        file=RES/f"p27_{key}.npz"
        m=json.loads(file.with_suffix(".json").read_text())
        assert sha(file)==m["sha"] and m["old"]
        if key=="gain":
            for k,h in m["code"].items():assert sha(ROOT/"tools"/k)==h
            check_code("p11_step.cpp",m["source"])
            x=np.load(file,allow_pickle=False)["values"]
        else:
            z=np.load(file,allow_pickle=False)
            v=z["diag"];y=z["history"]
    assert x.shape==(3,2048,6) and np.isfinite(x).all()
    rows=[]
    for k,name in enumerate(("dense2","coarse2","dense3")):
        gain=x[k,:,1]
        for cut in ("all","away_from_ties"):
            keep=np.ones(len(gain),bool) if cut=="all" else x[k,:,5]>1.e-8
            for lo,hi in [(0,10),(10,1e3),(1e3,1e6),(1e6,np.inf),(0,np.inf)]:
                ok=(gain>=lo)&(gain<hi)&keep
                if not ok.any():continue
                a=v[k,ok];w=y[k,1,ok,0];j=y[k,3,ok,0]
                row=dict(panel=name,filter=cut,lower=lo,upper=hi if np.isfinite(hi) else "open",
                    histories=int(ok.sum()),parents=len(np.unique(np.flatnonzero(ok)//8)),
                    linear_median=np.median(a[:,4]),finite_median=np.median(a[:,9]),
                    beyond_10x=a[:,10].mean(),beyond_100x=a[:,11].mean(),opposite=a[:,12].mean(),
                    joint_minus_frozen=(j-w).mean(),p95_abs_change=np.quantile(abs(j-w),.95),
                    gain_vs_linear=spearmanr(gain[ok],a[:,4]).statistic if len(np.unique(gain[ok]))>1 else "",
                    gain_vs_finite=spearmanr(gain[ok],a[:,9]).statistic if len(np.unique(gain[ok]))>1 else "")
                rows.append(row)
    put("gain_summary",rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    check(p.parse_args().write)
