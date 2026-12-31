"""Prepare base-simulator inputs once. Score directions are fixed without future labels."""
from wa_fields import *
from mx_flow import result,Task,dep
from pathlib import Path
import json,os,sys
from qx_stats import export
def prepare(k,out):
    d,t=earlier(k)
    a=d["anchor"];z=probes(a.astype(float));target=goals(t["G"],d["L"])
    n=len(a)
    assert a.shape==(n,2,4,30,48)and d["basis"].shape==(n,2,30,8,48)
    assert target.shape==(n,2,2,30,48)
    assert all(np.isfinite(v).all()for v in (*d.values(),z,target))
    np.testing.assert_allclose(length(z),1.,atol=1.e-9)
    np.savez(out/"input.npz",**d,probe=z.astype("f"))
    np.savez(out/"labels.npz",theta=target.astype("f"),g=t["G"])
    result(dict(split=k,n=n,probes=z.shape[2],checks=int(n*2),maxerr=float(abs(length(z)-1.).max())))
def plan():
    q={k:Task("mx_wabase.py",(k,),files=SOURCES+parts(k,False))for k in GROUP}
    q["summary"]=Task("mx_wabase.py",("summary",),tuple(q))
    return q
def close(out):
    rows=[json.loads((dep(k)/"result.json").read_text())for k in GROUP]
    export(out/"fields.csv",rows)
    result(dict(n=sum(x["n"]for x in rows),checks=sum(x["checks"]for x in rows),err=max(x["maxerr"]for x in rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:prepare(sys.argv[1],out)
