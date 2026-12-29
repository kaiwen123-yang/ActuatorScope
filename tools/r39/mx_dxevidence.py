"""Build a physically correlated update coordinate system from issued histories."""
import json
from mx_dxobs import groups,SPLIT,frame
from dx_evidence import *

def work(g,out):
    src=verify(DIR/"dxobs"/g)
    with np.load(src/"history.npz")as r:raw=dict(r)
    with np.load(verify(DIR/"dxdata"/g,False)/"packets.npz")as v:d=subset(v)
    rows=[]
    co=geo=None
    for i in range(len(raw["mode"])):
        observed=frame(raw,i)
        packet=frame(d,i)
        if geo is None or not np.array_equal(packet["q"],geo.q0):
            geo=Geometry(packet["q"]);co=compile_geo(packet)
        vals=inputs_for_update(packet,observed,information(geo,co,packet,observed))
        np.testing.assert_allclose(vals["z"],observed["theta"],atol=1.e-10)
        np.testing.assert_allclose(np.sqrt((vals["root"]**2).sum(1)),observed["ev"][observed["mode"],:,0],atol=1.e-7)
        rows.append(vals)
    a=pack(rows)
    assert a["features"].shape==(len(rows),6,277)
    save(out/"coords.npz",**a)
    result(dict(group=g,n=len(rows)))

def plan():
    verify_graph("dxobs",True)
    jobs={g:Task("mx_dxevidence.py",(g,),files=EFILES)for split in SPLIT for g in groups(split)}
    jobs["summary"]=Task("mx_dxevidence.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    g=sys.argv[1]
    if g=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        n=sum(r["n"]for r in rows)
        assert n==11072
        result(dict(examples=n,features=277,coordinates=49,axes=6))
    else:work(g,Path(os.environ["MX_OUT"]))
