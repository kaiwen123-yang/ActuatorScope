"""Fresh, signed, matched test of an unsupported-coordinate mask. All variants keep the same later update."""
from mx_tdeplan import (FILES,DIR,TOP,Path,os,sys,np,json,Task,verify,dep,result,export,network,tl,correct,
                       prior,model_vector,identify,infer,context,material,install,later,finish,pack,plant,
                       passage,response,OBSERVE,UPDATE,CUT,FIRST,SPEC,tag)
from mx_tdbfit import models
from tdd_wave import commands,virtual,prediction
from mx_tdf import SHAPE
ROOTS=(4893031,4893032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
RULES=("initial","transfer","supported","no_dead","classic4")
NAMES=("hold",*RULES)
F=FILES+("mx_tdeplan.py","mx_tddplan.py","mx_tddscore.py","mx_tdf.py","mx_tdgplan.py","mx_tdgscore.py",
          TOP/"experiments/r39/tdg_plan.md",DIR/"tdf/summary/done.json",DIR/"tdc/summary/done.json")
def bank(d,co,nets):
    main,head=nets
    base,x=prior(d,co,main)
    revised=correct(head,x,base,.5)
    protected=revised.copy();protected[SHAPE]=base[SHAPE]
    removed=revised.copy();removed[55:61]=base[55:61]
    assert np.array_equal(d.cmd[:10],np.broadcast_to(d.q,(10,6)))
    assert abs(base[SHAPE]).max()<1.e-10
    w=x[81:148].copy();w[7:]=0.
    smooth=infer(d,co,None,0,w,1)
    b=[[smooth,(model_vector(d.geo,z,2),dict(z=z))]for z in (base,revised,protected,removed)]
    b.append([identify(d,co,m,None,4,0.)for m in (0,2)])
    return b
def waves(r,i,d,co,models0):
    fixed=commands(d,r,i)
    ys=[];seq=[];params=[]
    for b in models0:
        z=b[1][1]["z"];params.append(z)
        u=[*fixed,*(virtual(d,co,z,t)[0]for t in (0,1))]
        ys.append(np.stack([prediction(d,co,z,v,False)for v in u]))
        seq.append(np.stack(u)[:,16:])
    return dict(y=np.stack(ys),u=np.stack(seq),prefix=d.obs,z=np.stack(params))
def run(r,i,group="dev",spec=SPEC):
    nets=(network(),models("transfer"))
    cases=[];forecast=[];cache={}
    for h,rep,den in spec:
        d,co=context(r,i,h,den,rep=rep,case=group,cut=CUT)
        tr,pr,g=material(r,i,"brake",h,group)
        key=h,den
        if key not in cache:
            b=bank(d,co,nets)
            cache[key]=(d.obs.copy(),b,[install(d,co,z)[0]for z in b])
            if den==2:forecast.append(waves(r,i,d,co,b))
        prefix,bs,actions=cache[key]
        np.testing.assert_array_equal(d.obs,prefix)
        items=[]
        for m,u in zip(bs,actions):
            fb=passage(tr,pr,g,r,i,den,rep,d.cmd+u,OBSERVE)
            seen=later(d,fb,u)
            v,after,proof=finish(seen,co,d.cmd,m)
            total=u+v
            assert not u[:FIRST].any()and not v[:UPDATE].any()
            assert abs(total).max()<.001500001 and abs(d.cmd+total-d.q).max()<.120000001
            assert abs(np.diff(total+d.cmd,axis=0)).max()<.025000001
            a,z=response(seen,co,after,d.cmd+total)
            items.append(dict(wire=total,prefix=fb["obs"],first=m[1][1]["z"][:7],param=z[:7],forecast=a))
        cases.append(dict(**pack(items),base=d.cmd,observed=d.obs))
    v=pack(cases);f=pack(forecast)
    assert len(f["prefix"])==2 and all(np.isfinite(z).all()for z in (*v.values(),*f.values()))
    if len(spec)==8:
        for j in (0,1,4,5):
            np.testing.assert_array_equal(v["wire"][j,:,:UPDATE],v["wire"][j+2,:,:UPDATE])
    plant.robot.cache_clear();return v,f
def plan():
    q={tag(r,i):Task("mx_tdgplan.py",(r,i),files=F)for r,i in POP}
    q["summary"]=Task("mx_tdgplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        meta=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"inputs.csv",meta)
        result(dict(parents=len(POP),forecasts=len(POP)*2*len(RULES)*5,
               actions=len(POP)*len(SPEC)*len(RULES),methods=NAMES))
    else:
        r,i=map(int,sys.argv[1:])
        v,w=run(r,i)
        np.savez(out/"plans.npz",**v)
        np.savez(out/"waves.npz",**w)
        result(dict(root=r,parent=i,peak=float(abs(v["wire"]).max())))
