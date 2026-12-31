"""Correct the physical peak-clock diagnostic at matched integration resolution.
The real simulator's cost and all original closures remain unchanged."""
from zt_input import *
from mx_zsdiag import quality
from qx_stats import export
from pathlib import Path
import os
def score(out):
    x,t=timed_trace("fit",36)
    approx=x["ref"]
    exact=x["integrated"]
    # Original diagnostic compared the full-stage maximum with single samples. Only this check changes.
    r,old=quality(x,t,36);v,z=quality(dict(x,ref=exact),t,36)
    assert r==v
    for a,b in zip(old,z):
        if a["model"]!="physical":assert a==b
    f=approx[...,30:43];p=exact[...,30:43]
    assert (p>=f-1.e-10).all()
    gap=p.max(2)-f.max(2)
    info=[dict(channel=z[j]["channel"],parents=36,mechanisms=72,
            frame_median=np.median(gap[...,j]),frame_max=gap[...,j].max(),
            mislabeled_before=int(old[j]["missed"]),corrected_miss=int(z[j]["missed"]))for j in range(13)]
    # Temporal causality only involves precommitted perturbations. Match the original positive and negative label.
    active=(basis().cumsum(0)>0).repeat(6,axis=1)
    past=~active.T
    delta=t["derivative"]
    leak=float(np.max(abs(delta[:,:,:,past])))
    assert leak<1.e-6,leak
    full=x["base"][:,:,0][...,PEAK]
    err=float(abs(full-np.maximum(p.max(2),x["past"])).max())
    export(out/"peaks.csv",z);export(out/"alignment.csv",v);export(out/"shift.csv",info)
    result(dict(training=36,mechanisms=2,futures=2,calls=36*484,peak_gap=err,leak=leak))
def plan():return {"summary":Task("mx_zsalign.py",files=TF+("mx_zsdiag.py","qx_stats.py")+inputs_for("fit",36))}
if __name__=="__main__":score(Path(os.environ["MX_OUT"]))
