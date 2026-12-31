"""Separate errors from changing only feedback, only object and their interaction."""
from qx_stats import *
from mx_qxcross import CASES
import os
def dist(x):return np.sqrt(np.mean(x*x,axis=tuple(range(1,x.ndim))))
def unit(r,i):
    p=verify(DIR/"qxcross"/name(r,i));z=dict(np.load(p/"diagnostic.npz"))
    cmd=z["cmd"][:,:,25:];w=z["wave"];y=z["y"]
    gap=json.loads((p/"result.json").read_text())["gap"]
    # Order: true/full, true/five terms, estimated/full, estimated/five terms.
    def terms(x):return np.stack((x[1]-x[0],x[3]-x[2],x[2]-x[0],x[3]-x[1],x[3]-x[0],(x[3]-x[2])-(x[1]-x[0])))
    u=terms(cmd);a=terms(w);b=terms(y)
    zeta=b[:,1:]-b[:,:1]
    d=a[:,1:]-a[:,:1]
    counts=(abs(u)>1.e-9).any(-1)
    assert not counts[:,:2,0].any()
    metrics=dict(command_mrad=dist(u)*1000,force_N=dist(a[...,0]),
        current_A=dist(a[...,1:7]),shaft_Nm=dist(a[...,7:13]),dforce_N=dist(d[...,0]),
        dcurrent_A=dist(d[...,1:7]),dshaft_Nm=dist(d[...,7:13]),
        dslide_N=abs(zeta[:,:,1]).mean(1),dIrms_A=abs(zeta[:,:,16:22]).mean((1,2)),
        dTrms_Nm=abs(zeta[:,:,22:28]).mean((1,2)),dIpeak_A=abs(zeta[:,:,28:34]).mean((1,2)),
        dTpeak_Nm=abs(zeta[:,:,34:40]).mean((1,2)))
    # Effect of proxy on the same packets of the unmodified full-feedback execution.
    signal=z["signal"][[0,2],:,1:]
    sig=dist(signal[...,0]-signal[...,1])
    return np.stack(list(metrics.values()),-1),list(metrics),sig,gap
def analyze(out):
    v=[unit(r,i)for r,i in ids()]
    tags=["feedback_true","feedback_est","object_full","object_proxy","both","interaction"]
    x=np.stack([q[0]for q in v]);sig=np.stack([q[2]for q in v])
    rows,pair=compare(tags,x,v[0][1],[("both","object_full"),("feedback_true","object_full"),("feedback_est","feedback_true")])
    export(out/"effects.csv",rows);export(out/"pairs.csv",pair)
    same,_=compare(["truth","estimate"],sig[...,None],["same_history_N"],[])
    export(out/"same.csv",same)
    return dict(roots=ROOTS,n=len(v),models=[43201],slots=["hold","nr","full"],cases=CASES,
        max_gap=np.max([q[3]for q in v],0).tolist(),paired_rows=len(pair),units=tags)
def plan():return {"effects":Task("mx_qxdelta.py",files=("mx_qxcross.py","qx_stats.py")+receipt("qxcross"))}
if __name__=="__main__":result(analyze(Path(os.environ["MX_OUT"])))
