"""Post-hoc branch-specific feasibility, with one prefix and exact packet equivalence classes."""
from base39 import *
from jobs39 import job,run
import elastic_score39 as old
from elastic_score39 import plan,truth,plant,data,ROOT,R,PILOT,TEST,MASS,CACHED,CASES,METHODS
from itertools import product

STATIC=[Path(m.__file__)for m in (old,plan,truth,plant,data)]
TOL=1.e-7
POLICIES=("active","direct","probability","state","static","angle","reference")
PROBLEMS=("free","loads","position","torque","pareto")
OBS=("none","packet","full")
NAMES=("elastic_frontier","elastic_mechanical_arms","elastic_frontier_groups")
CHECK=R/"elastic_pareto_pilot.json"
LOCK=R/"elastic_pareto.json"


def source():
    return {**old.source(),**signed(__file__,*STATIC)}


def feasibility(price):
    diff=price-price[:,:1,:,:,:1]
    y=-diff[...,14]
    d=(diff[...,1:13]>TOL).any(-1)
    q=diff[...,0]>TOL
    f=diff[...,13]>TOL
    limits=dict(free=np.ones_like(d),loads=~d,position=~(d|q),torque=~(d|f),pareto=~(d|q|f))
    assert all(x[:,0,:,:,0].all()for x in limits.values())
    return y,limits,diff


def classes(observed,mode):
    n,p=observed.shape[:2]
    if mode=="none":
        return np.zeros((n,p,5),int),1
    if mode=="full":
        return np.broadcast_to(np.arange(5),(n,p,5)),5
    match=(observed[:,:,:,None]==observed[:,:,None]).all((-1,-2))
    return match.argmax(3)[:,:,CACHED],3


def ideal(benefit,valid,labels,bins):
    n,p=benefit.shape[:2]
    assert labels.shape==(n,p,5)
    total=np.zeros((n,p,2))
    policies=np.zeros((n,p,2,5),int)
    for b in range(bins):
        region=labels==b
        score=np.einsum("npdwj,npw->npdj",benefit,region*MASS)
        invalid=((~valid)&region[:,:,None,:,None]).any(3)
        best=np.where(invalid,-np.inf,score)
        total+=best.max(-1)
        answer=best.argmax(-1)
        policies=np.where(region[:,:,None],answer[...,None],policies)
    valuation=total.mean(2)
    assert (valuation[:,0]>=-1.e-10).all()
    prefix=valuation.argmax(1)
    a=np.arange(n)
    selected=policies[a,prefix]
    index=a[:,None,None],prefix[:,None,None],np.arange(2)[None,:,None],np.arange(5)[None,None,:],selected
    assert valid[index].all()
    optimum=valuation[a,prefix]
    np.testing.assert_allclose(optimum,(benefit[index]*MASS).sum(-1).mean(-1),rtol=0.,atol=1.e-11)
    return optimum,prefix,index,valuation


def pilot():
    h=truth.prefix(PILOT)
    y,z,gap=feasibility(truth.readout(PILOT))
    err=0.
    tests=0
    for role,obs in product(PROBLEMS,OBS):
        labels,bins=classes(h,obs)
        opt,_,_,vals=ideal(y,z[role],labels,bins)
        for i in range(8):
            scores=[]
            for p in range(7):
                val=0.
                for cue in range(2):
                    for label in set(labels[i,p]):
                        world=np.flatnonzero(labels[i,p]==label)
                        feasible=[j for j in range(17)if all(z[role][i,p,cue,b,j]for b in world)]
                        cand=[sum(MASS[w]*y[i,p,cue,w,j]for w in world)for j in feasible]
                        val+=.5*max(cand,default=-np.inf)
                assert np.isfinite(val)==np.isfinite(vals[i,p])
                if np.isfinite(val):
                    err=max(err,abs(val-vals[i,p]))
                scores.append(val)
                tests+=1
            err=max(err,abs(max(scores)-opt[i]))
    assert err<1.e-10
    write(CHECK,dict(source=source(),tests=tests,error=err,fixture=sha(truth.PROBE)))
    print(tests,err,flush=True)


def files(k,c):
    file=ROOT/"score"/("pareto_"+k+"_"+c)
    return tuple(file.with_suffix(s)for s in (".csv",".json"))


def group(k,c):
    assert k in TEST
    a=plan.get(k)
    p0=a["prefix"]
    sel=plan.get(k,c)["choice"]
    price=truth.readout(k,c)
    sensor=truth.prefix(k,c)
    y,z,gap=feasibility(price)
    n=len(y)
    i=np.arange(n)
    g=np.arange(2)[None,:,None]
    w=np.arange(5)[None,None,:]
    rows=[]
    remember={}
    def record(name,mode,pre,ids,vals=None):
        delta=gap[ids]
        no=z["pareto"][ids]
        charge=z["loads"][ids]
        marks=price[ids]
        groups=["early_soft","early_stiff","late_soft","late_stiff","none","mixture"]
        for j,tag in enumerate(groups):
            weight=MASS if j==5 else np.eye(5)[j]
            avg=lambda x:float((x*weight).sum(-1).mean())
            benefit=avg(-delta[...,14])
            chosen_allowed=avg(no)
            if mode!="policy"and name=="pareto":
                assert abs(chosen_allowed-1.)<1.e-12
            obj=dict(case=c,tag=k,mode=mode,rule=name,arm=tag,parents=n,
                combined_gain=benefit,angle_mrad=avg(-delta[...,0]),external_mNm=avg(-1000.*delta[...,13]),
                bad=avg(~charge),angle_worse=avg(delta[...,0]>TOL),torque_worse=avg(delta[...,13]>TOL),
                acceptable=chosen_allowed,improved=avg(no&(-delta[...,14]>TOL)),
                actual_angle=avg(marks[...,0]),actual_external_mNm=avg(1000.*marks[...,13]),
                nonzero=float((pre!=0).mean()),
                retained=float(np.isfinite(vals[i,p0[:,0]]).mean())if vals is not None else "")
            rows.append(obj)
    for tag in POLICIES:
        j=METHODS.index(tag)
        p=p0[:,j]
        record(tag,"policy",p,(i[:,None,None],p[:,None,None],g,w,sel[:,j][:,:,CACHED]))
    for mode in OBS:
        labels,bins=classes(sensor,mode)
        for tag in PROBLEMS:
            opt,p,ids,values=ideal(y,z[tag],labels,bins)
            remember[mode,tag]=opt
            record(tag,mode,p,ids,values)
    for tag in PROBLEMS:
        assert (remember["full",tag]>=remember["packet",tag]-1.e-10).all()
        assert (remember["packet",tag]>=remember["none",tag]-1.e-10).all()
    for mode in OBS:
        assert (remember[mode,"free"]>=remember[mode,"loads"]-1.e-10).all()
        for tag in ("position","torque"):
            assert (remember[mode,"loads"]>=remember[mode,tag]-1.e-10).all()
            assert (remember[mode,tag]>=remember[mode,"pareto"]-1.e-10).all()
    f,r=files(k,c)
    export(f,rows)
    write(r,dict(source=source(),old=sha(old.RESULT),file=sha(f),parents=n))


def report():
    from collections import defaultdict
    by=defaultdict(list)
    allrows=[]
    for k,c in truth.FULL:
        f,r=files(k,c)
        assert read(r)==dict(source=source(),old=sha(old.RESULT),file=sha(f),parents=512)
        for q in table(f):
            allrows.append(q)
            by[q["case"],q["mode"],q["rule"],q["arm"]].append(q)
    optimal=[]
    actual=[]
    for key,rows in by.items():
        assert len(set(q["tag"]for q in rows))==8
        measures={k:np.mean([float(x[k])for x in rows]) if v!=""else "" for k,v in list(rows[0].items())[6:]}
        row=dict(zip(("case","mode","rule","arm"),key),parents=4096,**measures)
        (actual if key[1]=="policy"else optimal).append(row)
    assert len(optimal)==180 and len(actual)==84
    # An independent arm-weighted reconstruction of previously locked control means.
    registered=table(R/"elastic_control.csv")
    err=[]
    for x in actual:
        if x["arm"]!="mixture":
            continue
        v=next(v for v in registered if v["case"]==x["case"]and v["stratum"]=="mixture"and v["policy"]==x["rule"])
        for a,b,factor in (("combined_gain","gain",1.),("angle_mrad","angle",1.),("external_mNm","moment",1000.),
                    ("actual_angle","actual_mrad",1.),("actual_external_mNm","actual_Nm",1000.),("bad","arm_bad",1.)):
            err.append(abs(x[a]-factor*float(v[b])))
    assert max(err)<1.e-9
    for name,rows in zip(NAMES,(optimal,actual,allrows),strict=True):
        export(R/(name+".csv"),rows)
    write(LOCK,dict(source=source(),reference=sha(old.RESULT),rows=len(allrows),checks=len(err),error=max(err)))
    print(len(err),max(err),flush=True)


def graph():
    deps=[]
    for k,c in truth.FULL:
        j=k+"_"+c
        deps.append(j)
        yield job(j,["elastic_pareto39.py","group",k,c],files(k,c),sources=STATIC,
               inputs=[old.RESULT,truth.FIRST,truth.SECOND,truth.REAL,CHECK])
    yield job("summary",["elastic_pareto39.py","report"],[LOCK,*[R/(k+".csv")for k in NAMES]],
            deps=deps,sources=STATIC,inputs=[old.RESULT,R/"elastic_control.csv"])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("elasticpareto",graph(),dict(cpu=7,gpu=1),check="--check"in sys.argv)
    else:
        {"pilot":pilot,"group":group,"report":report}[cmd](*sys.argv[2:])
