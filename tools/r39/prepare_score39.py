"""Whole 28-step controller results and post-hoc opportunity under two independently revealed task cues."""
from base39 import *
from scipy.stats import t as student
import prepare_choice39 as rule
from prepare_choice39 import train,sim,pred,d,TEST,PILOT,CONDITIONS,MODELS,FIRST,HANDS,ROOT,R,BEFORE,AFTER
from jobs39 import job,run

KEYS=("value_mrad","qualified_mrad","gain_mrad","bad","harm")
CHECKS=(*HANDS[1:],"masked","DID_direct")
METHODS=tuple(m+"_"+move for m in HANDS for move in ("read","masked"))
FINAL=R/"prepare_results.json"
STATIC=[Path(a.__file__)for a in (rule,train,sim,pred,d)]
assert len(CHECKS)==10 and len(METHODS)==18


def source():
    return {**rule.source(),**signed(__file__,*STATIC)}


def actual_cost(price):
    inc=price-price[:,:1,:,:,:1]
    gain=-inc[...,0]
    adverse=(inc[...,1:]>1.e-7).any(-1)
    harm=gain< -1.e-7
    qualified=np.where(adverse,0.,gain)
    value=qualified-.5*adverse-.5*harm
    return value,qualified,gain,adverse,harm,inc[...,1:]


def limit(utility,eq):
    # Use a single prefix for both directions AND both load hypotheses.
    b=utility.mean(3).max(-1).mean(2)
    h=utility.max(-1).mean((2,3))
    x=np.where(eq,b,h)
    n=len(b)
    at=b.max(1)
    best=x.max(1)
    both=h.max(1)
    i=np.arange(n)
    choose=np.where(b>=at[:,None]-1.e-12,x,-np.inf).argmax(1)
    left=best-x[i,choose]
    certain=x[i,choose]-at
    assert (left>=-1.e-10).all()and (certain>=-1.e-10).all()and(best<=both+1.e-10).all()
    np.testing.assert_allclose((both-best)+left+certain,both-at,atol=1.e-10)
    return dict(blank=at,full=both,read=best,direct_value=certain,switching=left,possible=(left>.01),
       natural=x[:,0],distinct=(~eq).mean(1)),x


def prediction(plan,model,idx,visible,real,truth,belief):
    # The controller saw only its own prefix and the task cue. Reweight the corresponding branches.
    n=len(plan)
    r=np.arange(n)
    i=r[:,None,None]
    load=np.arange(2)[None,None,:]
    task=np.arange(2)[None,:,None]
    arm=plan[:,None,None]
    world=(i,arm,task,load,idx)
    future=truth["motion"][world].astype("d")
    q=model["final"]
    lo=q[i,arm,task,0,idx].astype("d")
    hi=q[i,arm,task,1,idx].astype("d")
    w=belief[:,None,:,None,None]
    expect=lo+w*(hi-lo)
    rms=np.mean(np.sqrt(np.mean((future-expect)**2,axis=3)),axis=(1,2))
    end=real["end"][r,plan]
    means=model["end"][r,plan]
    position=means[:,:1,2]+belief*(means[:,1:,2]-means[:,:1,2])
    state_error=1000.*abs(position-end[:,:,2]).mean(1)
    scale=np.array(pred.LOADS)
    forecast=scale[0]+belief*(scale[1]-scale[0])
    goal=np.where(visible[:,16:17]<=168,visible[:,15:16],visible[:,:1])
    # The actual two post-prefix inertias may differ within one parent.
    target=goal.reshape(n,2)
    load_error=abs(forecast-target).mean(1)
    y0=model["head"][r,plan,:,:,:3]
    sensor=real["sensor"][r,plan]
    # The pre-action sensor forecast uses equal weights, not the posterior from those same packets.
    current=np.sqrt(np.mean((sensor[...,2]-y0[...,2].mean(1,keepdims=True))**2,axis=(1,2)))
    return dict(shaft_Nm=rms[:,1],future_mrad=rms[:,0]*1000.,future_current_A=rms[:,2],prefix_A=current,
        angle_mrad=state_error,load_kgm2=load_error,heavy_mse=((belief-np.array([0.,1.]))**2).mean(1))


def counts(name,prefix,post,first,last,real,truth,device,candidate):
    n=len(prefix)
    row=np.arange(n)
    cue=np.arange(2)[None,:,None]
    w=np.arange(2)[None,None,:]
    q=np.arange(n)[:,None,None],prefix[:,None,None],cue,w
    masked=np.broadcast_to(first["masked"][row,prefix,:,None],(n,2,2))
    response=last["selected"][row,prefix]
    select=response if post else masked
    mass=last["mass"][row,prefix]if post else np.full((n,2),.5)
    ids=(*q,select)
    score,qual,gain,bad,harm,excess=actual_cost(truth["price"])
    outcomes=[a[ids]for a in (score,qual,gain,bad,harm)]
    mean=lambda x:x.mean((1,2))
    event=lambda x:x.any(2).mean(1)
    vectors={k:(event(a)if k in ("bad","harm")else mean(a))
             for k,a in zip(KEYS,outcomes,strict=True)}
    revised=truth["command"][ids]
    other=truth["command"][(*q,masked)]
    assert (revised[:,:,:,0]==other[:,:,:,0]).all()
    changed=(abs(revised-other)>1.e-7).any(-1)
    changed_policy=select!=masked
    assert not (changed&~changed_policy).any()
    metrics=prediction(prefix,candidate,select,device,real,truth,mass)
    vectors.update(nonzero=(prefix!=0).astype(float),pulse_mrad=1000.*np.abs(d.AMPLITUDE[prefix]),
         other_prefix=(prefix!=first["choice"][:,1]).astype(float),updates=event(changed_policy),
         sent=event(changed),changed=event(truth["changed"][ids]),arm_bad=mean(outcomes[3]),
         worst_mrad=outcomes[2].min((1,2)),premium_predicted=first["benefit"],**metrics)
    assert all(q.shape==(n,)and np.isfinite(q).all()for q in vectors.values())
    return vectors,excess[ids]


def files(group,case):
    f=ROOT/"scores"/(group+"_"+case)
    return f.with_suffix(".npz"),f.with_suffix(".json")


def score(group,case):
    assert group in TEST
    prior=rule.before(group)
    response=rule.after(group,case)
    gold=sim.charges(group,case)
    future=sim.prefix(group,case,False)
    same=(future["sensor"][:,:,0]==future["sensor"][:,:,1]).all((2,3))
    device=d.get(group,True)["z"][CONDITIONS.index(case)].reshape(-1,31)
    available,ceiling=limit(actual_cost(gold["price"])[0],same)
    info,cap=limit(actual_cost(gold["price"])[1],same)
    forecast={m:pred.get(group,m) for m in pred.VARIANTS}
    series={}
    load={}
    for m in HANDS:
        b="arrival"if m in FIRST else m
        a=prior[b]
        posterior=response[b]
        p=a["choice"][:,FIRST.index(m)if m in FIRST else 0]
        v=forecast[train.parent(b)]
        for update in (False,True):
            key=m+("_read" if update else "_masked")
            values,raw=counts(m,p,update,a,posterior,future,gold,device,v)
            np.testing.assert_array_less(values["value_mrad"],ceiling[np.arange(len(p)),p]+1.e-8)
            np.testing.assert_array_less(values["qualified_mrad"],cap[np.arange(len(p)),p]+1.e-8)
            values["first_gap_mrad"]=info["read"]-cap[np.arange(len(p)),p]
            values["second_gap_mrad"]=cap[np.arange(len(p)),p]-values["qualified_mrad"]
            series[key]=np.column_stack(list(values.values()))
            load[key]=np.stack([(raw>1.e-7).sum((0,1,2)),raw.mean((0,1,2)),raw.clip(min=0.).mean((0,1,2)),raw.max((0,1,2))])
    if case=="none":
        assert abs(available["switching"]).max()<1.e-10
    if case=="late":
        assert same.all()and abs(info["switching"]).max()<1.e-10
    a,r=files(group,case)
    save(a,outcomes=np.stack([series[k]for k in METHODS]),charges=np.stack([load[k]for k in METHODS]),
       opportunity=np.stack([np.column_stack(list(q.values()))for q in (available,info)]))
    write(r,dict(source=source(),prefix=sha(BEFORE),reply=sha(AFTER),real=sha(sim.FINAL),case=case,group=group,
                 measurements=list(values),columns=list(info),cost=sha(a)))
    print(group,case,info["switching"].mean(),flush=True)


def report():
    means=[]
    intervals=[]
    burden=[]
    upper=[]
    spread=[]
    index={}
    for effect in CONDITIONS:
        measurements=[]
        records=[]
        scenarios=[]
        for k in TEST:
            p,r=files(k,effect)
            doc=read(r)
            assert doc["source"]==source()and doc["cost"]==sha(p)and doc["real"]==sha(sim.FINAL)
            index[r.name]=sha(r)
            arr=load(p)
            records.append(arr["outcomes"])
            measurements.append(arr["charges"])
            scenarios.append(arr["opportunity"])
            for j,name in enumerate(METHODS):
                spread.append(dict(condition=effect,program=d.KINDS[k],tag=k,policy=name,parents=512,
                    **dict(zip(doc["measurements"],arr["outcomes"][j].mean(0),strict=True))))
                if effect=="none":
                    spread[-1]["heavy_mse"]=""
        a=np.stack(records)
        assert a.shape[:3]==(8,18,512)
        c=np.stack(measurements)
        v=np.stack(scenarios)
        assert doc["measurements"][:5]==list(KEYS)
        for j,name in enumerate(METHODS):
            values=a[:,j].mean((0,1))
            vals=dict(zip(doc["measurements"],values,strict=True))
            if effect=="none":
                vals["heavy_mse"]=""
            means.append(dict(condition=effect,policy=name,parents=4096,
                 minimum=float(a[:,j,:,doc["measurements"].index("worst_mrad")].min()),**vals))
            if name.endswith("_read"):
                for b,label in enumerate(sim.sim.COST_NAMES[1:]):
                    q=c[:,j,:,b]
                    burden.append(dict(condition=effect,policy=name,component=label,arms=16384,
                         increased=int(q[:,0].sum()),average=q[:,1].mean(),positive=q[:,2].mean(),maximum=q[:,3].max()))
        for i,name in enumerate(("value","qualified")):
            upper.append(dict(condition=effect,utility=name,parents=4096,**dict(zip(doc["columns"],
                   v[:,i].mean((0,1)),strict=True))))
        get=lambda z:a[:,METHODS.index(z),:,:5]
        main=get("active_read")
        for other in CHECKS:
            if other=="DID_direct":
                gap=(main-get("active_masked"))-(get("direct_read")-get("direct_masked"))
            elif other=="masked":
                gap=main-get("active_masked")
            else:
                gap=main-get(other+"_read")
            center=gap.mean((0,1))
            half=student.isf(.025/200.,511)*np.sqrt(gap.var(1,ddof=1).sum(0)/512)/8.
            for j,key in enumerate(KEYS):
                intervals.append(dict(condition=effect,against=other,measure=key,parents=4096,groups=8,
                     difference=center[j],lower=center[j]-half[j],upper=center[j]+half[j],family=200,
                     better=int((gap[...,j]>1.e-10).sum()),worse=int((gap[...,j]<-1.e-10).sum())))
    assert len(intervals)==200 and len(means)==72 and len(burden)==432
    select=lambda x,y:next(a for a in intervals if a["condition"]=="early"and a["against"]==x and a["measure"]==y)
    chosen=next(v for v in means if v["condition"]=="early"and v["policy"]=="active_read")
    counts=float(chosen["other_prefix"])
    tests=dict(changed=counts>.1,net=select("direct","qualified_mrad")["lower"]>0.,
               information=select("DID_direct","qualified_mrad")["lower"]>0.,
               burden=select("direct","bad")["upper"]<=0.,harm=select("direct","harm")["upper"]<=0.)
    for k,v in (("policies",means),("cells",spread),("pairs",intervals),("charges",burden),("opportunity",upper)):
        export(R/f"prepare_{k}.csv",v)
    write(FINAL,dict(source=source(),input=sha(sim.FINAL),files=index,observed=counts,comparisons=len(intervals),
              requirements={k:bool(v)for k,v in tests.items()},passed=bool(all(tests.values()))))
    print("preregistered",tests,counts,flush=True)


def pilot():
    # The pilot contains real simulation outcomes. Use arbitrary actions satisfying the observation masks.
    g=sim.charges(PILOT,"early")
    q=sim.prefix(PILOT,"early",False)
    m=pred.get(PILOT,"arrival")
    sensor=q["sensor"]
    rng=np.random.default_rng(393981)
    group=len(sensor)
    p=rng.integers(0,7,group)
    equal=(sensor[:,:,0]==sensor[:,:,1]).all((2,3))
    upper,x=limit(actual_cost(g["price"])[0],equal)
    a=dict(masked=rng.integers(0,17,(group,7,2)),choice=np.column_stack([p]*5),benefit=np.zeros(group))
    idx=rng.integers(0,17,(group,7,2,2))
    idx[:,:,:,1]=np.where(equal[...,None],idx[:,:,:,0],idx[:,:,:,1])
    response=dict(selected=idx,mass=np.full((group,7,2),.5))
    z=d.get(PILOT,True)["z"][0].reshape(-1,31)
    values,raw=counts("active",p,True,a,response,q,g,z,m)
    assert raw.shape==(group,2,2,12)
    assert (values["value_mrad"]<=x[np.arange(group),p]+1.e-8).all()
    print(raw.shape,len(values),upper["switching"].mean(),flush=True)


def graph():
    names=[]
    for k,m in sim.ACTIVE:
        key=k+"_"+m
        yield job(key,["prepare_score39.py","score",k,m],files(k,m),sources=STATIC,inputs=[sim.FINAL,BEFORE,AFTER])
        names.append(key)
    artifacts=[R/f"prepare_{k}.csv"for k in ("policies","cells","pairs","charges","opportunity")]
    yield job("summary",["prepare_score39.py","report"],[*artifacts,FINAL],deps=names,sources=STATIC,inputs=[sim.FINAL])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        run("preparescore",graph(),dict(cpu=5,gpu=1),check="--check"in sys.argv)
    elif cmd=="score":
        score(sys.argv[2],sys.argv[3])
    else:
        {"pilot":pilot,"report":report}[cmd]()
