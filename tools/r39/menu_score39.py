"""Matched controller estimates. Evaluate both primary claims without replacing one by the other."""
from base39 import *
from jobs39 import job,run
from scipy.stats import t as student
import menu_decide39 as plan
from menu_decide39 import learn,old,sim,pred,plant,METHODS,CHECKS,WAYS,TEST,ROOT,R,PILOT,data,d,LIBRARIES,CONDITIONS,FIRST,REPLY
from feedback_screen39 import actual_cost,limit

KEYS=("U","Q","G","D","H")
STATIC=[Path(v.__file__)for v in (plan,learn,sim,pred,plant,data)]
CHECK=R/"motion_score_pilot.json"
LOCK=R/"motion_results.json"
OUT=("means","pairs","cells","loads","forecast","opportunity","root")
TOTAL=300
assert len(CHECKS)*len(KEYS)*4==TOTAL


def source():
    return {**plan.source(),**signed(__file__,*STATIC)}


def files(k,c):
    a=ROOT/"score"/(k+"_"+c+".npz")
    return a,a.with_suffix(".json")


def row(price,p,s,ids):
    assert np.array_equal(ids[0],0)
    n=len(price)
    idx=np.arange(n)[:,None,None],p[:,None,None],np.arange(2)[None,:,None],np.arange(2)[None,None,:],s
    aim=price[idx]
    relative=aim-price[:,0,:,:,0]
    g=-relative[...,0]
    adverse=(relative[...,1:]>1.e-7).any(-1)
    harm=g< -1.e-7
    q=np.where(adverse,0.,g)
    u=q-.5*adverse-.5*harm
    each=lambda x:x.mean((1,2))
    event=lambda x:x.any(2).mean(1)
    alternative=price[np.arange(n),p][:,:,:,ids]
    available=~(alternative[...,1:]-price[:,0,:,:,:1,1:]>1.e-7).any(-1)
    impossible=~available.any(-1)
    assert not(impossible&~adverse).any()
    return dict(U=each(u),Q=each(q),G=each(g),D=event(adverse),H=event(harm),
             arm_D=each(adverse),arm_H=each(harm),blocked=event(impossible),
             shared=available.all(2).any(2).mean(1),nonzero=(p!=0).astype(float),nondefault=event(s!=0),
             track_mrad=each(aim[...,0]),peak_A=each(aim[...,9]),peak_Nm=each(aim[...,11]),
             dose_A2s=.56*each(aim[...,10]**2),worst=g.min((1,2))),relative[...,1:]


def model_errors(k,truth,x,first):
    n=len(x["prefix"])
    p=x["prefix"][:,0]
    slots=x["slot"][:,0]
    sample=x["belief"][np.arange(n),p]
    assert np.allclose(x["union"][:,0],np.array(sim.indices("balanced"))[slots])
    actual=truth["active"][...,4:7]
    i=np.arange(n)[:,None,None]
    a=np.arange(n)
    t=np.arange(2)[None,:,None]
    result=[]
    for m in ("balanced","static"):
        q=pred.get(k,m)
        ends=q["end"][a,p]
        target=first["end"][a,p]
        forecast=q["final"]
        low,high=[forecast[i,p[:,None,None],t,b,slots].astype("d")for b in (0,1)]
        values=[]
        for factor in (np.full_like(sample,.5),sample):
            y=low+factor[:,None,:,None,None]*(high-low)
            z=ends[:,:1,:]+factor[...,None]*(ends[:,1:,:]-ends[:,:1,:])
            rms=np.sqrt(np.mean((y-actual)**2,3)).mean((1,2))
            current=abs(z[...,2]-target[...,2]).mean(1)
            values.append(np.column_stack([rms*1000.,current*1000.]))
        result.append(np.stack(values))
    return np.stack(result)


def group(k,c):
    decision=sim.choice(k,c)
    first=sim.prefix(k,c,False)
    truth=sim.prices(k,c)
    price=truth["price"]
    equal=(first["sensor"][:,:,0]==first["sensor"][:,:,1]).all((2,3))
    caps,upper={},[]
    for m in LIBRARIES:
        q=actual_cost(price[...,sim.indices(m),:])[1]
        value,cap=limit(q,equal)
        if c in ("none","late"):
            assert abs(value["switching"]).max()<1.e-10
        upper.append(np.column_stack(list(value.values())))
        caps[m]=cap
    obs=[]
    loads=[]
    for j,(tag,(model,_,_))in enumerate(WAYS.items()):
        p=decision["prefix"][:,j]
        s=decision["union"][:,j]
        lib=plan.family(model)
        ids=sim.indices(lib)
        np.testing.assert_array_equal(np.asarray(ids)[decision["slot"][:,j]],s)
        vals,raw=row(price,p,s,ids)
        assert (vals["Q"]<=caps[lib][np.arange(len(p)),p]+1.e-9).all()
        obs.append(np.column_stack(list(vals.values())))
        loads.append(np.stack([(raw>1.e-7).sum((0,1,2)),raw.mean((0,1,2)),raw.clip(min=0).mean((0,1,2)),raw.max((0,1,2))]))
    prediction=model_errors(k,truth,decision,first)
    ref=data.get(k)["options"]
    pos=truth["active"][...,4]
    p=decision["prefix"][:,0]
    error=first["body"][np.arange(len(p)),p,:,:,4]
    expected=np.sqrt(((pos-ref[:,:,None])**2).sum(3)/28.+(error**2).sum(-1)[:,None]/28.)*1000.
    np.testing.assert_allclose(expected.mean((1,2)),obs[0][:,list(vals).index("track_mrad")],atol=1.e-10,rtol=0.)
    a,r=files(k,c)
    save(a,actual=np.stack(obs),loads=np.stack(loads),ideal=np.stack(upper),forecast=prediction)
    write(r,dict(source=source(),tag=k,condition=c,first=sha(FIRST),reply=sha(REPLY),ground=sha(sim.TESTED),
             labels=list(vals),capacity=list(value),truth=sha(a)))


def report():
    out={q:[]for q in OUT}
    metadata={}
    for c in CONDITIONS:
        outcomes=[]
        for k in TEST:
            f,r=files(k,c)
            row0=read(r)
            assert row0["source"]==source()and row0["truth"]==sha(f)and row0["ground"]==sha(sim.TESTED)
            metadata[r.name]=sha(r)
            z=load(f)
            outcomes.append(z)
            for j,m in enumerate(METHODS):
                vals=z["actual"][j].mean(0)
                out["root"].append(dict(condition=c,method=m,tag=k,program=d.KINDS[k],parents=512,
                          **dict(zip(row0["labels"],vals,strict=True))))
        actual,burden,upper,forecasts=[np.stack([o[x]for o in outcomes])for x in ("actual","loads","ideal","forecast")]
        assert actual.shape[:3]==(16,16,512)
        groups=np.concatenate((actual[:8],actual[8:]),2)
        assert groups.shape[:3]==(8,16,1024)
        assert row0["labels"][:5]==list(KEYS)
        for j,m in enumerate(METHODS):
            for i,q in enumerate(groups[:,j]):
                out["cells"].append(dict(condition=c,method=m,group=i,program=d.KINDS[TEST[i]],parents=1024,
                       **dict(zip(row0["labels"],q.mean(0),strict=True))))
            out["means"].append(dict(condition=c,method=m,parents=8192,
                minimum=float(groups[:,j,:,-1].min()),**dict(zip(row0["labels"],groups[:,j].mean((0,1)),strict=True))))
            for b,label in enumerate(plant.sim.COST_NAMES[1:]):
                a=burden[:,j,:,b]
                out["loads"].append(dict(condition=c,method=m,component=label,arms=8192*4,
                      increased=int(a[:,0].sum()),average=a[:,1].mean(),positive=a[:,2].mean(),maximum=a[:,3].max()))
        for j,m in enumerate(LIBRARIES):
            x=upper[:,j].mean((0,1))
            out["opportunity"].append(dict(condition=c,library=m,parents=8192,**dict(zip(row0["capacity"],x,strict=True))))
        for j,m in enumerate(("balanced","static")):
            for i,w in enumerate(("prior","posterior")):
                y=forecasts[:,j,i].mean((0,1))
                out["forecast"].append(dict(condition=c,model=m,update=w,parents=8192,
                        angle_mrad=y[0],shaft_mNm=y[1],current_mA=y[2],terminal_mrad=y[3]))
        get=lambda key:groups[:,METHODS.index(key),:,:5]
        for m in CHECKS:
            gap=(get("active")-get(m))if m!="DID_direct"else(
               (get("active")-get("masked"))-(get("direct")-get("direct_masked")))
            center=gap.mean((0,1))
            err=student.isf(.025/TOTAL,1023)*np.sqrt(gap.var(1,ddof=1).sum(0)/1024.)/8.
            for j,label in enumerate(KEYS):
                out["pairs"].append(dict(condition=c,against=m,measure=label,parents=8192,groups=8,
                         family=TOTAL,difference=center[j],lower=center[j]-err[j],upper=center[j]+err[j],
                         positive=int((gap[...,j]>1.e-10).sum()),negative=int((gap[...,j]<-1.e-10).sum())))
    assert len(out["pairs"])==TOTAL and len(out["means"])==64 and len(out["root"])==1024
    pick=lambda m,k:next(z for z in out["pairs"]if z["condition"]=="early"and z["against"]==m and z["measure"]==k)
    tests={}
    for key in ("original","direct"):
        tests[key]=dict(Q=bool(pick(key,"Q")["lower"]>0),D=bool(pick(key,"D")["upper"]<=0),H=bool(pick(key,"H")["upper"]<=0))
    count=sum(int(z["different"])for z in table(R/"motion_first_counts.csv")if z["model"]=="balanced")
    tests["direct"].update(changed=count>819.2,information=bool(pick("DID_direct","Q")["lower"]>0))
    for name,rows in out.items():
        export(R/f"motion_{name}.csv",rows)
    write(LOCK,dict(source=source(),first=sha(FIRST),second=sha(REPLY),truth=sha(sim.TESTED),
          groups=metadata,tests=tests,changed=count,comparisons=TOTAL))
    print(tests,count,flush=True)


def pilot():
    v,h,x=sim.initial(PILOT,"early")
    price,trace=plant.run(d.KINDS[PILOT],h,x,v["options"],*sim.pool.library(v["options"],sim.union()),detail=True)
    rng=np.random.default_rng(397110)
    n=len(price)
    diff=[]
    for m in LIBRARIES:
        choices=sim.indices(m)
        p=rng.integers(0,7,n)
        s=rng.integers(0,17,(n,2,2))
        y,excess=row(price,p,np.array(choices)[s],choices)
        representative=actual_cost(price[...,choices,:])
        for i in range(n):
            z=[]
            for cue in (0,1):
                arms=[]
                for w in (0,1):
                    idx=i,p[i],cue,w,s[i,cue,w]
                    arms.append([field[idx]for field in representative[:5]])
                z.append([*np.mean(arms,axis=0)[:3],*np.max(arms,axis=0)[3:]])
            diff.append(max(abs(np.mean(z,0)-[y[key][i]for key in KEYS])))
        if m=="balanced":
            selection=np.array(choices)[s]
            rows=trace[np.arange(n)[:,None,None],p[:,None,None],np.arange(2)[None,:,None],np.arange(2)[None,None,:],selection]
            mock=dict(prefix=p[:,None],slot=s[:,None],union=selection[:,None],belief=np.full((n,7,2),.5))
            metrics=model_errors(PILOT,dict(active=rows),mock,x)
            np.testing.assert_array_equal(metrics[:,0],metrics[:,1])
    assert max(diff)<1.e-10
    write(CHECK,dict(source=source(),parents=n,assignments=len(diff),gap=float(max(diff)),equal=True))
    print(max(diff),flush=True)


def graph():
    order=[]
    for k,c in sim.HELD:
        tag=k+"_"+c
        order.append(tag)
        yield job(tag,["menu_score39.py","group",k,c],files(k,c),sources=STATIC,
                inputs=[FIRST,REPLY,sim.TESTED,sim.READY,pred.LOCK,CHECK])
    yield job("summary",["menu_score39.py","report"],[LOCK,*[R/f"motion_{k}.csv"for k in OUT]],deps=order,
               inputs=[FIRST,REPLY,sim.TESTED,CHECK],sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("motionscore",graph(),dict(cpu=6,gpu=1),check="--check"in sys.argv)
    else:
        {"pilot":pilot,"group":group,"report":report}[cmd](*sys.argv[2:])
