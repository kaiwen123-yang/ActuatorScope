"""Matched output-refinement comparison. No mechanism label or future response enters a proposal."""
from mx_tddplan import F,DIR,TOP,Task,job,verify,dep,result,export,Path,np,os,json,sys,POP
from tdd_wave import machines,factor,correct,KINDS
from tda_tangent import prior,model_vector
from tag_system import (context,install,finish,material,later,passage,plant,pack,response,
             network,tl,posterior,identify,infer,estimator,CUT,FIRST,OBSERVE,UPDATE)
from mx_tnplan import SPEC,tag
RULES=("initial",*KINDS,"raw_transfer","physical_full","physical4","tl4")
NAMES=("hold",*RULES)
FILES=F+("mx_tddplan.py","mx_tdeplan.py","mx_tdeexec.py","tag_system.py","mx_tagplan.py",
       "mx_tagexec.py",TOP/"experiments/r39/tde_design.md",DIR/"taeexec/summary/done.json")
def engine():
    net,heads=machines()
    return net,heads,tl("coupled"),factor()
def hypotheses(d,co,main,heads,old,scale):
    z,x=prior(d,co,main)
    base=z.copy()
    # Smooth model starts at the same seven-coordinate prior as the shaped model, not its fitted point.
    init=x[81:148].copy()
    init[7:]=0.
    smooth=infer(d,co,None,0,init,1)
    options={"initial":z}
    options.update({k:correct(heads[k],x,base,scale)for k in KINDS})
    for t in ("physical","transfer"):
        k="physical_full" if t=="physical"else "raw_transfer"
        options[k]=correct(heads[t],x,base,1.)
    banks={k:[smooth,(model_vector(d.geo,q,2),dict(z=q))] for k,q in options.items()}
    banks["physical4"]=[identify(d,co,m,None,4,0.)for m in (0,2)]
    est=estimator(d,old)
    banks["tl4"]=[identify(d,co,m,est,4,.38)for m in (0,2)]
    assert set(banks)==set(RULES)
    return banks
def single(r,i,h,rep,den,machines,group="dev"):
    d,co=context(r,i,h,den,rep=rep,case=group,cut=CUT)
    tr,pr,g=material(r,i,"brake",h,group)
    banks=hypotheses(d,co,*machines)
    rows=[]
    for k in RULES:
        b=banks[k]
        u,t=install(d,co,b)
        obs=passage(tr,pr,g,r,i,den,rep,d.cmd+u,OBSERVE)
        seen=later(d,obs,u)
        move,after,p=finish(seen,co,d.cmd,b)
        assert not u[:FIRST].any()and not move[:UPDATE].any()
        add=u+move
        assert abs(add).max()<=.001500001 and abs(d.cmd+add-d.q).max()<=.120000001
        assert abs(np.diff(d.cmd+add,axis=0)).max()<.02500001
        q,z=response(seen,co,after,d.cmd+add)
        rows.append(dict(wire=add,prefix=obs["obs"],first=b[1][1]["z"][:7],
                param=z[:7],forecast=q,cert=np.stack([t,p])))
    return dict(**pack(rows),base=d.cmd,observed=d.obs)
def generate(r,i,group="dev",spec=SPEC):
    nets=engine();v=pack([single(r,i,*q,nets,group)for q in spec])
    plant.robot.cache_clear()
    if len(spec)==8:
        for l in (0,1,4,5):np.testing.assert_array_equal(v["wire"][l,:,:UPDATE],v["wire"][l+2,:,:UPDATE])
    assert all(np.isfinite(x).all()for x in v.values())
    return v
def plan():
    q={tag(r,i):Task("mx_tdeplan.py",(r,i),files=FILES)for r,i in POP}
    q["summary"]=Task("mx_tdeplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        meta=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"ready.csv",meta)
        result(dict(n=len(meta),names=NAMES,conditions=len(meta)*8,scale=factor()))
    else:
        r,i=map(int,sys.argv[1:])
        q=generate(r,i);np.savez(out/"policies.npz",**q)
        result(dict(root=r,i=i,peak=float(abs(q["wire"]).max())))
