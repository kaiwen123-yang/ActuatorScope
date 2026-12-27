"""Frozen paired evaluation. One independent parent per history, not per hypothetical future."""
from base39 import *
from scipy.stats import t as student
from jobs39 import job,run
import prepare_score39 as old
import phase_policy39 as rule
from phase_policy39 import pred,train,d,sim,TEST,PILOT,CONDITIONS,CASES,MEMBERS,CHOICES,ROOT,R,FIRST,AFTER,data
from prepare_score39 import actual_cost,limit,KEYS

FINAL=R/"phase_results.json"
PILOT_FILE=R/"phase_score_v2_pilot.json"
STATIC=[Path(a.__file__)for a in (rule,train,sim,pred,d,data,old)]
HANDS={name:(*CHOICES,*MEMBERS[name][1:])for name in CASES}
CHECKS={name:(*h[1:],"masked","DID_direct")for name,h in HANDS.items()}
METHODS={name:tuple(m+"_"+move for m in h for move in ("read","masked"))for name,h in HANDS.items()}
K=600
assert (sum(map(len,CHECKS.values()))+2)*4*5==K


def source():
    return {**rule.source(),**signed(__file__,*STATIC)}


def prediction(plan,model,idx,visible,real,truth,belief,name):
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
    # Error concerns the receptor at k=168, conditional on the case. No-change may be outside the prior.
    delay=name=="delay"
    u,v=pred.DELAY if delay else pred.LOADS
    forecast=u+belief*(v-u)
    target=np.where(visible[...,16]<=168,visible[...,22 if delay else 15],visible[...,6 if delay else 0])
    error=abs(forecast-target).mean(1)
    y0=model["head"][r,plan,:,:,:3]
    sensor=real["sensor"][r,plan]
    # The pre-action sensor forecast uses equal weights, not the posterior from those same packets.
    current=np.sqrt(np.mean((sensor[...,2]-y0[...,2].mean(1,keepdims=True))**2,axis=(1,2)))
    return dict(shaft_Nm=rms[:,1],future_mrad=rms[:,0]*1000.,future_current_A=rms[:,2],prefix_A=current,
        angle_mrad=state_error,parameter_MAE=error,class_mse=((belief-np.array([0.,1.]))**2).mean(1))


def counts(name,prefix,post,first,last,real,truth,device,candidate,metrics0):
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
    score,qual,gain,bad,harm,excess=metrics0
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
    metrics=prediction(prefix,candidate,select,device,real,truth,mass,name)
    # Integral over 28 ticks at 50 Hz. Electrical input energy and thermal limits are not measured.
    energy=.56*truth["price"][ids][...,10]**2
    energy0=.56*truth["price"][:,0,:,:,0,10]**2
    dose=mean(energy-energy0)
    different=(abs(revised-truth["command"][:,0,:,:,0])>1.e-7).any(-1)|(prefix[:,None,None]!=0)
    vectors.update(nonzero=(prefix!=0).astype(float),pulse_mrad=1000.*np.abs(data.pulse(name)[prefix,2]),
         other_prefix=(prefix!=first["choice"][:,1]).astype(float),updates=event(changed_policy),
         sent=event(changed),changed=event(different),arm_bad=mean(outcomes[3]),
         prep_rad2s=.02*(data.pulse(name)[prefix]**2).sum(1),I2_A2s=mean(energy),extra_I2_A2s=dose,
         track_mrad=mean(truth["price"][ids][...,0]),grid_current_A=mean(truth["price"][ids][...,9]),
         grid_shaft_Nm=mean(truth["price"][ids][...,11]),
         worst_mrad=outcomes[2].min((1,2)),premium_predicted=first["benefit"],**metrics)
    assert all(q.shape==(n,)and np.isfinite(q).all()for q in vectors.values())
    return vectors,excess[ids]


def files(k,name,c):
    f=ROOT/"check"/sim.key(k,name,c)
    return f.with_suffix(".npz"),f.with_suffix(".json")


def score(k,name,c):
    assert k in TEST
    prior=rule.before(k,name)
    response=rule.after(k,name,c)
    gold=sim.charges(k,name,c)
    future=sim.prefix(k,name,c,False)
    same=(future["sensor"][:,:,0]==future["sensor"][:,:,1]).all((2,3))
    device=data.plant(k,name,c)["z"]
    prices=actual_cost(gold["price"])
    available,ceiling=limit(prices[0],same)
    info,cap=limit(prices[1],same)
    forecast={m:pred.get(k,name,m)for m in pred.model.VARIANTS if (name,m)in data.ROUTES}
    series={}
    load={}
    for m in HANDS[name]:
        b="arrival"if m in CHOICES else m
        a=prior[b]
        posterior=response[b]
        p=a["choice"][:,CHOICES.index(m)if m in CHOICES else 0]
        v=forecast[train.parent(b)]
        for update in (False,True):
            key=m+("_read"if update else "_masked")
            values,raw=counts(name,p,update,a,posterior,future,gold,device,v,prices)
            np.testing.assert_array_less(values["value_mrad"],ceiling[np.arange(len(p)),p]+1.e-8)
            np.testing.assert_array_less(values["qualified_mrad"],cap[np.arange(len(p)),p]+1.e-8)
            values["first_gap_mrad"]=info["read"]-cap[np.arange(len(p)),p]
            values["second_gap_mrad"]=cap[np.arange(len(p)),p]-values["qualified_mrad"]
            values["would_benefit"]=info["possible"].astype(float)
            series[key]=np.column_stack(list(values.values()))
            load[key]=np.stack([(raw>1.e-7).sum((0,1,2)),raw.mean((0,1,2)),raw.clip(min=0.).mean((0,1,2)),raw.max((0,1,2))])
    if c in ("late","none"):
        assert same.all()and abs(info["switching"]).max()<1.e-10 and abs(available["switching"]).max()<1.e-10
    a,r=files(k,name,c)
    save(a,outcomes=np.stack([series[tag]for tag in METHODS[name]]),
           charges=np.stack([load[tag]for tag in METHODS[name]]),
           opportunity=np.stack([np.column_stack(list(q.values()))for q in (available,info)]))
    write(r,dict(source=source(),prefix=sha(FIRST),reply=sha(AFTER),real=sha(sim.FINAL),case=c,version=name,group=k,
                 measurements=list(values),columns=list(info),cost=sha(a)))
    print(k,name,c,info["switching"].mean(),flush=True)


def interval(name,c,other,gap):
    assert gap.shape==(8,512,5)
    center=gap.mean((0,1))
    half=student.isf(.025/K,511)*np.sqrt(gap.var(1,ddof=1).sum(0)/512)/8.
    return [dict(version=name,condition=c,against=other,measure=key,parents=4096,groups=8,
             difference=center[j],lower=center[j]-half[j],upper=center[j]+half[j],family=K,
             positive=int((gap[...,j]>1.e-10).sum()),negative=int((gap[...,j]<-1.e-10).sum()))
             for j,key in enumerate(KEYS)]


def report():
    means=[]
    intervals=[]
    burden=[]
    upper=[]
    spread=[]
    index={}
    for effect in CONDITIONS:
        primary={}
        for name in CASES:
            measurements=[]
            records=[]
            scenarios=[]
            def hide(z):
                if effect=="none":
                    z["class_mse"]=""
                z["parameter_unit"]="ms"if name=="delay"else"kg m^2"
                return z
            for k in TEST:
                p,r=files(k,name,effect)
                doc=read(r)
                assert doc["source"]==source()and doc["cost"]==sha(p)and doc["real"]==sha(sim.FINAL)
                index[r.name]=sha(r)
                arr=load(p)
                records.append(arr["outcomes"])
                measurements.append(arr["charges"])
                scenarios.append(arr["opportunity"])
                for j,desc in enumerate(METHODS[name]):
                    spread.append(hide(dict(version=name,condition=effect,program=d.KINDS[k],tag=k,policy=desc,
                         parents=512,**dict(zip(doc["measurements"],arr["outcomes"][j].mean(0),strict=True)))))
            a=np.stack(records)
            assert a.shape[:3]==(8,len(METHODS[name]),512)
            c=np.stack(measurements)
            v=np.stack(scenarios)
            assert doc["measurements"][:5]==list(KEYS)
            for j,desc in enumerate(METHODS[name]):
                vals=dict(zip(doc["measurements"],a[:,j].mean((0,1)),strict=True))
                means.append(hide(dict(version=name,condition=effect,policy=desc,parents=4096,
                     minimum=float(a[:,j,:,doc["measurements"].index("worst_mrad")].min()),**vals)))
                if desc.endswith("_read"):
                    for b,label in enumerate(sim.bank.sim.COST_NAMES[1:]):
                        q=c[:,j,:,b]
                        burden.append(dict(version=name,condition=effect,policy=desc,component=label,arms=16384,
                             increased=int(q[:,0].sum()),average=q[:,1].mean(),positive=q[:,2].mean(),maximum=q[:,3].max()))
            for i,metric in enumerate(("value","qualified")):
                upper.append(dict(version=name,condition=effect,utility=metric,parents=4096,
                        **dict(zip(doc["columns"],v[:,i].mean((0,1)),strict=True))))
            get=lambda z:a[:,METHODS[name].index(z),:,:5]
            main=get("active_read")
            primary[name]=main
            for other in CHECKS[name]:
                if other=="DID_direct":
                    gap=(main-get("active_masked"))-(get("direct_read")-get("direct_masked"))
                elif other=="masked":
                    gap=main-get("active_masked")
                else:
                    gap=main-get(other+"_read")
                intervals.extend(interval(name,effect,other,gap))
        for other in ("local","pulse"):
            intervals.extend(interval("lead",effect,other,primary["lead"]-primary[other]))
    assert len(intervals)==600 and len(means)==192 and len(burden)==1152 and len(spread)==1536
    assert len({(z["version"],z["condition"],z["against"],z["measure"])for z in intervals})==K
    select=lambda x,y:next(a for a in intervals if a["version"]=="lead"and a["condition"]=="early"
                           and a["against"]==x and a["measure"]==y)
    chosen=next(v for v in means if v["version"]=="lead"and v["condition"]=="early"and v["policy"]=="active_read")
    counts=float(chosen["other_prefix"])
    tests=dict(changed=counts>.1,net=select("direct","qualified_mrad")["lower"]>0.,
               information=select("DID_direct","qualified_mrad")["lower"]>0.,
               burden=select("direct","bad")["upper"]<=0.,harm=select("direct","harm")["upper"]<=0.)
    for k,v in (("policies",means),("cells",spread),("pairs",intervals),("charges",burden),("opportunity",upper)):
        export(R/f"phase_{k}.csv",v)
    write(FINAL,dict(source=source(),input=sha(sim.FINAL),files=index,observed=counts,comparisons=len(intervals),
              requirements={k:bool(v)for k,v in tests.items()},passed=bool(all(tests.values()))))
    print("preregistered",tests,counts,flush=True)


def pilot():
    checks={}
    for name in CASES:
        g=sim.charges(PILOT,name,"early")
        q=sim.prefix(PILOT,name,"early",False)
        m=pred.get(PILOT,name,"arrival")
        sensor=q["sensor"]
        rng=np.random.default_rng(394015)
        group=len(sensor)
        p=rng.integers(0,7,group)
        equal=(sensor[:,:,0]==sensor[:,:,1]).all((2,3))
        price=actual_cost(g["price"])
        upper,x=limit(price[0],equal)
        a=dict(masked=rng.integers(0,17,(group,7,2)),choice=np.column_stack([p]*5),benefit=np.zeros(group))
        idx=rng.integers(0,17,(group,7,2,2))
        idx[:,:,:,1]=np.where(equal[...,None],idx[:,:,:,0],idx[:,:,:,1])
        reply=dict(selected=idx,mass=np.full((group,7,2),.5))
        z=data.plant(PILOT,name,"early")["z"]
        values,raw=counts(name,p,True,a,reply,q,g,z,m,price)
        assert raw.shape==(group,2,2,12)
        assert (values["value_mrad"]<=x[np.arange(group),p]+1.e-8).all()
        for i in range(group):
            scores=[]
            for cue in (0,1):
                arms=[]
                for w in (0,1):
                    j=idx[i,p[i],cue,w]
                    y=g["price"][i,p[i],cue,w,j]-g["price"][i,0,cue,w,0]
                    np.testing.assert_array_equal(y[1:],raw[i,cue,w])
                    gain=-y[0]
                    bad=max(y[1:])>1.e-7
                    harm=gain< -1.e-7
                    good=0. if bad else gain
                    arms.append([good-.5*(bad+0.)-.5*harm,good,gain,bad,harm])
                scores.append([*np.mean(arms,axis=0)[:3],*np.max(arms,axis=0)[3:]])
            np.testing.assert_allclose(np.mean(scores,axis=0),[values[k][i]for k in KEYS],atol=1.e-12,rtol=0.)
        checks[name]=dict(parents=group,choices=group*4)
    samples=np.random.default_rng(394016).normal(size=(8,512,5))
    out=interval("lead","early","direct",samples)
    for j,row in enumerate(out):
        v=samples[...,j]
        width=sum(float(np.linalg.norm(x-x.mean()))**2/(512*511)for x in v)**.5*student.ppf(1-.025/600.,511)/8.
        np.testing.assert_allclose([row["lower"],row["upper"]],[v.mean()-width,v.mean()+width],atol=1.e-11,rtol=0.)
    write(PILOT_FILE,dict(source=source(),checks=checks,mean_tests=5))
    print(checks,flush=True)


def graph():
    names=[]
    for k,name,c in sim.ACTIVE:
        key=sim.key(k,name,c)
        yield job(key,["phase_score39.py","score",k,name,c],files(k,name,c),sources=STATIC,
                  inputs=[sim.FINAL,FIRST,AFTER,PILOT_FILE])
        names.append(key)
    artifacts=[R/f"phase_{k}.csv"for k in ("policies","cells","pairs","charges","opportunity")]
    yield job("summary",["phase_score39.py","report"],[*artifacts,FINAL],deps=names,sources=STATIC,inputs=[sim.FINAL])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(PILOT_FILE)["source"]==source()
        run("phasescore",graph(),dict(cpu=10,gpu=1),check="--check"in sys.argv)
    elif cmd=="pilot":
        pilot()
    elif cmd=="score":
        score(*sys.argv[2:])
    else:
        assert cmd=="report"
        report()
