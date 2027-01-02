"""Freeze development candidate generation before any scores exist. Selection and physical outcomes are separate graphs."""
from mx_taa import FILES,DIR,TOP,Task,verify,dep,result,export,Path,os,sys,json,np
from taa_control import (branches,network,belief,front,prepare,first,second,propose,context,
         pack,plant,PREP,DIRECTIONS,SIGHT)
from mx_tufit import paths
from mx_tnplan import SPEC,tag
from tt_repair import prior,estimate
from tq_control import material,passage,later
from mx_tlfit import model as tl
ROOTS=(4960031,4960032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
ALT=("physical1","physical4","plain1","partial1","uncross1","physical_warm","neural_warm")
F=FILES+("mx_tadplan.py","mx_twplan.py","mx_twexec.py","mx_tufit.py","mx_taa.py","mx_tnplan.py",
         DIR/"taa/summary/done.json",TOP/"experiments/r39/tad_plan.md",
         *(p/"done.json" for k in ("plain","uncross")for p in paths(k)))
def build():
    return dict(state=network(),plain=network("plain"),uncross=network("uncross"),coupled=tl("coupled"))
def alternatives(r,i,h,den,rep,b,nets,group):
    d,co=context(r,i,h,den,rep=rep,case=group)
    assert np.array_equal(d.cmd,b["raw"])and np.array_equal(d.obs,b["prefix"][0])
    tr,pr,g=material(r,i,"brake",h,group)
    actions=[];received=[]
    for label in ALT:
        if label.endswith("warm"):
            rule=label.split("_")[0]
            old=estimate(d,co,None if rule=="physical"else prior(d,nets,"neural"))
            first_move,_=first(d,co,prepare(d,co,old,24),"plain")
            data=passage(tr,pr,g,r,i,den,rep,d.cmd+first_move)
            u=later(d,data,first_move)
            new=estimate(u,co,None if rule=="physical"else prior(u,nets,"neural"),old)
            fix,_=second(front(d,first_move),d.cmd,co,prepare(u,co,new,38),"plain")
            change=first_move+fix
            received.append(u.obs)
        else:
            key="plain"if label=="plain1"else "uncross"if label=="uncross1"else "state"
            mode="classic"if label.startswith("physical")else "partial"if label=="partial1"else key
            bank,w=belief(d,co,nets[key],int(label[-1]),mode)
            change,_=propose(d,co,bank,"plain",prepare(d,co,bank,24))
        actions.append(change)
    a=np.stack(actions)
    assert not a[:,:24].any()and abs(a).max()<.001500001
    return a,np.stack(received)
def run(r,i,group="dev",spec=SPEC):
    nets=build();cases=[]
    for h,rep,den in spec:
        v=branches(r,i,h,den,rep,group,nets["state"])
        v["alt"],v["update"]=alternatives(r,i,h,den,rep,v,nets,group)
        cases.append(v)
    d=pack(cases)
    if len(spec)==8:
        for den in range(2):
            idx=np.arange(den,8,2)
            # The policy making the early choice has no gain or late noise identity.
            np.testing.assert_array_equal(d["pre"][idx],np.broadcast_to(d["pre"][idx[0]],d["pre"][idx].shape))
        for j in (0,1,4,5):
            # Under masking, repeated late noise cannot reach construction or value features.
            for key in ("wire","context","features"):
                np.testing.assert_array_equal(d[key][j,:,0],d[key][j+2,:,0])
    plant.robot.cache_clear()
    assert all(np.isfinite(q).all()for q in d.values())
    return d
def plan():
    q={tag(r,i):Task("mx_tadplan.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_tadplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"locks.csv",a)
        result(dict(n=len(a),first=len(POP)*len(SPEC),prescriptions=len(POP)*len(SPEC)*(len(PREP)*len(SIGHT)*len(DIRECTIONS)+len(ALT)),
              baselines=ALT))
    else:
        r,i=map(int,sys.argv[1:]);d=run(r,i)
        np.savez(out/"plans.npz",**d)
        result(dict(root=r,index=i,amplitude=float(abs(d["wire"]).max()),alt_amplitude=float(abs(d["alt"]).max())))
