"""Repeat the B response supervision on the strong, discontinuous actuator library.
All source measurement packets are reused, only the physical hypotheses and tangents change.
"""
import json
from dx_mixture import *
HSTORE=MFILES+("mx_dxmixture.py",DIR/"dxmixture/summary/done.json")
def generate(d,co,geo):
    p=filter_bank(d,co,geo,True)
    f=encode(d,p)
    records=[]
    for j in range(3):
        outcome=[derivatives(d,co,geo,f["z"][j],j,d["changes"][k],fb=d["gain"][k],hard=True)for k in POSITIONS]
        records.append(outcome)
    y=np.array([[a for a,b in v] for v in records],dtype="f")
    J=np.array([[b for a,b in v] for v in records],dtype="f")
    return f,dict(base=y,jac=J)

def build(g,out):
    rows=packet_group(g)
    n=len(rows["q"])
    obs=[];sim=[]
    geo=None
    for i in range(n):
        d=at(rows,i)
        if geo is None or not np.array_equal(geo.q0,d["q"]):
            geo=Geometry(d["q"]);co=compile_geo(d)
        a,b=generate(d,co,geo)
        obs.append(a);sim.append(b)
        if i%16==15:print(g,i,flush=True)
    inputs=pack(obs);target=pack(sim)
    for t in (inputs,target):
        for x in t.values():assert np.isfinite(x).all()
    # Memory member must be identical to the smooth library without shaping active.
    p=verify(DIR/"dxmixture"/g,False)
    with np.load(p/"input.npz") as old:
        np.testing.assert_array_equal(old["z"][:,0],inputs["z"][:,0])
    with np.load(p/"tangent.npz")as old:
        for k,x in target.items():np.testing.assert_array_equal(old[k][:,0],x[:,0])
    save(out/"input.npz",**inputs)
    save(out/"tangent.npz",**target)
    result(dict(group=g,n=n))

def plan():
    verify_graph("dxmixture",True)
    groups=keys_shape("train")+keys_shape("tune")
    jobs={g:Task("mx_dxhardtape.py",(g,),files=HSTORE)for g in groups}
    jobs["summary"]=Task("mx_dxhardtape.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":
        rows=[json.loads((dep(g)/"result.json").read_text())for g in json.loads(os.environ["MX_DEPS"])]
        result(dict(groups=len(rows),records=sum(a["n"]for a in rows),reference="hard",memory_parity=True))
    else:build(k,Path(os.environ["MX_OUT"]))
