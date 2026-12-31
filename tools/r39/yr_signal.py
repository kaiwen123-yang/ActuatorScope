"""No outcomes are accepted to the selector. Build the exact lookup into the normalized input records."""
import mx_yhplan as H
import mx_ylplan as L
import mx_yqplan as Q
from mx_flow import DIR,TOP,Task,verify,dep,result
from pathlib import Path
import os,json,sys,numpy as np
from qx_stats import export
from yc_solve import T
PANELS={"old443":H.POP,"old446":L.POP,"held":Q.POP}
DESIGNS=("coarse","hybrid")
RULES=("as_is","T1","all_peak","neural","scenario","global","always")
F=("yr_signal.py","mx_yhplan.py","mx_yhseries.py","mx_ylplan.py","mx_ylbank.py","mx_yqplan.py","mx_yqbank.py",
    "yc_solve.py","zs_basis.py","qx_stats.py",TOP/"experiments/r39/yr_protocol.md")
def choose(x,a):
    # h = history, t = interval, j = channel. All candidate changes are available to the controller.
    K=x["K"][:,:,31:43].astype(float)
    electric=x["X"][:,:,18:30]
    past=x["past"][:,1:]
    pk=np.maximum(past,x["X"][:,:,31:43].max(1))
    base=np.concatenate((np.sqrt((electric**2).mean(1)),pk),-1)
    D=np.concatenate((x["DG"],x["D"]),1)[:,:,6:]
    upper=lambda v:np.maximum(0.,np.einsum("htja,ha->htj",v,a).max(1))
    q0=upper(K)/np.maximum(pk,1.e-6)
    q1=upper(x["joint_J"][:,:,1:].astype(float))/np.maximum(pk,1.e-6)
    slope=upper(D)/(np.maximum(base,1.e-6)+1.e-9)
    z=np.stack((q0[:,6],q0.max(-1),q1[:,6],slope.max(-1),np.maximum(q0,q1).max(-1)),-1)
    return np.column_stack((np.zeros(len(a),bool),z>.02,np.ones(len(a),bool))),z
def read(k,r,i):
    key=H.tag(r,i)
    if k=="old443":
        x=H.plans(r,i)
        a=np.load(verify(DIR/"yhplan"/key)/"plan.npz")["alpha"]
        return x,a,H.MODES
    if k=="old446":
        x=L.read(r,i)
        a=np.load(verify(DIR/"ylplan"/key)/"plans.npz")["alpha"]
        return x,a,L.POL
    x=Q.read(r,i);a=np.load(verify(Q.dest(r,i))/(key+".npz"))["alpha"]
    return x,a,Q.POL
def dimension(k):return DESIGNS if k=="held"else DESIGNS[:1]
def artifacts(k,r,i):
    if k=="old443":return (*H.asset(r,i),DIR/"yhplan"/H.tag(r,i)/"done.json")
    if k=="old446":return L.asset(r,i),DIR/"ylplan"/H.tag(r,i)/"done.json"
    return Q.asset(r,i),Q.dest(r,i)/"done.json"
def plan_one(k,out):
    gates=[];risk=[];dose=[]
    for r,i in PANELS[k]:
        x,v,m=read(k,r,i)
        flows=[];branch=[];proportion=[]
        for d in dimension(k):
            small="smaller"if k=="old443"else "small"if k=="old446"else "small_"+d
            a=v[:,m.index(d)];b=v[:,m.index(small)]
            assert np.all((abs(a-b).max(-1)<1.e-9)|(abs(b-a*.36).max(-1)<1.e-9))
            flags,meter=choose(x,a)
            flows.append(flags);branch.append(meter)
            proportion.append(np.stack((abs(a@T.T).max(-1),abs(b@T.T).max(-1)),-1))
        gates.append(np.stack(flows));risk.append(np.stack(branch));dose.append(np.stack(proportion))
    z=np.stack(gates);r=np.stack(risk)
    assert np.isfinite(r).all()and z.shape==(len(PANELS[k]),len(dimension(k)),3,len(RULES))
    np.savez(out/"choice.npz",gate=z,risk=r,dose=np.stack(dose))
    result(dict(panel=k,n=len(z),counts=z.sum((0,2)).tolist()))
def prepare(keys,script):
    q={}
    for k in keys:
        fs=tuple(p for r,i in PANELS[k]for p in artifacts(k,r,i))
        q[k]=Task(script,(k,),files=F+fs)
    q["summary"]=Task(script,("summary",),tuple(q));return q
def entry(keys):
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[]
        for k in keys:
            x=json.loads((dep(k)/"result.json").read_text())
            for mode,t in zip(dimension(k),x["counts"]):
                rows.append(dict(panel=k,design=mode,histories=3*x["n"],**dict(zip(RULES,t))))
        export(out/"trigger.csv",rows);result(dict(n=sum(len(PANELS[k])for k in keys),tests=len(rows)))
    else:plan_one(sys.argv[1],out)
