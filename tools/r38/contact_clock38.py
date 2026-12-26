"""Audit effective signal changes separately from ROS arrival frequency and sequence numbers."""
import sys
import hashlib
import numpy as np
import contact_bag38 as bag
from contact_bag38 import ROOT,MEMBERS,inputs
from core38 import sha,signed,read,write
from closed38 import export
from after38 import wait_stage


def counts(x,t):
    assert x.ndim==2 and len(x)==len(t)
    change=np.r_[True,(np.diff(x,axis=0)!=0.).any(1)]
    zero=(x==0).all(1)
    mark=np.flatnonzero(change)
    widths=np.diff(np.r_[t[mark],t[-1]])*1.e-6
    starts=np.flatnonzero(~zero)
    finish=(t[-1]-t[starts[-1]+1])*1.e-6 if len(starts)and starts[-1]<len(t)-1 else (
            0. if len(starts)else (t[-1]-t[0])*1.e-6)
    moving=np.diff(t[change])*1.e-6
    return dict(values=len(x),runs=len(mark),unchanged=len(x)-len(mark),
        fraction_identical=(len(x)-len(mark))/(len(x)-1),zeros=int(zero.sum()),
        final_zero_ms=finish,max_constant_ms=widths.max(),max_zero_ms=widths[zero[mark]].max(initial=0.),
        max_nonzero_ms=widths[~zero[mark]].max(initial=0.),median_change_ms=np.median(moving)if len(moving)else "",
        dynamic_dimensions=int((np.ptp(x,axis=0)>0).sum()),peak_abs=abs(x).max(),
        sha256=hashlib.sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest())


def measure(key):
    a=inputs(key)
    q,v,i=np.split(a["joint"],3,1)
    t=a["joint_time"]
    rows=[]
    for label,x in (("position",q),("velocity_field",v),("effort",i),("position_effort",np.column_stack([q,i]))):
        rows.append(dict(record=key,view=label,**counts(x,t)))
    return rows


def check(scope):
    tags={"probe":["03_02","04_01"],"contact_fit":[k for k in MEMBERS if k.startswith("03_")],
          "contact":list(MEMBERS)}[scope]
    q=ROOT/(scope+"_checked.json")
    assert read(q)["version"]==bag.source() and read(q)["records"]==len(tags)
    rows=[]
    for tag in tags:
        rows.extend(measure(tag))
    table=ROOT/(scope+"_changes.csv")
    export(table,rows)
    write(ROOT/(scope+"_clock.json"),dict(files=len(tags),source=signed(__file__),input=sha(q),
        changes=sha(table),timing=sha(ROOT/(scope+"_timing.csv")),groups=sha(ROOT/(scope+"_files.csv"))))
    print("verified",len(tags),len(rows),flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="after":
        wait_stage(sys.argv[2])
        bag.collect(list(MEMBERS),"contact")
        check("contact")
    elif mode=="train":
        for key in MEMBERS:
            if key.startswith("03_"):
                assert bag.filename(key).with_suffix(".checked.json").exists()
        bag.collect([k for k in MEMBERS if k.startswith("03_")],"contact_fit")
        check("contact_fit")
    else:
        check(mode)
