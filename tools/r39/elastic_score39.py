"""Joint mechanical outcomes and a matched-policy observation audit. Never use a candidate as a parent."""
from base39 import *
from jobs39 import job,run
from scipy.stats import t as student
import elastic_policy39 as plan
import elastic_screen39 as diagnostic
from elastic_policy39 import learn,pred,observer,truth,revise,data,plant,ROOT,R,PILOT,TEST,CASES
from elastic_policy39 import METHODS,CHECKS,MASS,CACHED,FIRST,SECOND

POINTS=("value","qualified","gain","angle","moment","bad","harm")
STRATA=("mixture","early","late","none")
STATS=("angle_mrad","shaft_mNm","current_mA","external_mNm")
COMPARE=896
NAMES=("control","group","paired","loads","opportunity","forecast","modes")
STATIC=[Path(q.__file__)for q in (plan,diagnostic,learn,pred,truth,revise,data,plant)]
CHECK=R/"elastic_score_pilot.json"
RESULT=R/"elastic_results.json"


def source():
    return {**plan.source(),**signed(__file__,*STATIC)}


def fold(x,event=False):
    # First combine contact mechanisms in a task, then average the signs. A probability is not a count.
    assert x.shape[1:]==(2,5)
    op=np.any if event else np.mean
    a=op(x[:,:,:2],axis=2).mean(1)
    b=op(x[:,:,2:4],axis=2).mean(1)
    c=x[:,:,4].mean(1)
    return np.stack((.5*a+.25*b+.25*c,a,b,c),-1)


def values(price,p,chosen):
    n=len(p)
    i=np.arange(n)[:,None,None]
    g=np.arange(2)[None,:,None]
    w=np.arange(5)[None,None,:]
    s=chosen[:,:,CACHED]
    selected=price[i,p[:,None,None],g,w,s]
    base=price[:,0,:,:,0]
    gap=selected-base
    gain=-gap[...,14]
    hit=(gap[...,1:13]>1.e-7).any(-1)
    bad=gain< -1.e-7
    good=np.where(hit,0.,gain)
    utility=good-.5*hit-.5*bad
    impossible=(price[np.arange(n),p,...,1:13]-base[:,:,:,None,1:13]>1.e-7).any(-1).all(-1)
    assert not(impossible&~hit).any()
    weights=dict(value=fold(utility),qualified=fold(good),gain=fold(gain),angle=fold(-gap[...,0]),
          moment=fold(-gap[...,13]),bad=fold(hit,True),harm=fold(bad,True),
          any_angle_worse=fold(gap[...,0]>1.e-7,True),any_force_worse=fold(gap[...,13]>1.e-7,True),
          blocked=fold(impossible,True),arm_bad=fold(hit),arm_harm=fold(bad),actual_mrad=fold(selected[...,0]),
          actual_Nm=fold(selected[...,13]),actual_combined=fold(selected[...,14]),peak_A=fold(selected[...,9]),
          peak_Nm=fold(selected[...,11]),dose_A2s=fold(.56*selected[...,10]**2))
    return weights,gap[...,1:13],s


def mechanics(p,idx,observed,real,q,z):
    # Same precommitted feedback policy. Each forecast still generates its own future low-level messages.
    n=len(p)
    a=np.arange(n)
    r=a[:,None]
    d=np.arange(2)[None,:]
    out=[]
    for w,b in enumerate(CACHED):
        action=idx[:,:,w]
        target=real["motion"][r,p[:,None],d,w,action].astype("d")
        x=observed["end"][a,p,b]
        f0=q["state"][a,p][:,CACHED,:8]
        f1=z["state"][a,p,b][:,CACHED]
        prob=z["posterior"][a,p,b]
        def response(v):
            return np.stack([v[r,d,j,action]for j in range(5)],axis=2).astype("d")
        # Index the already selected preparation before considering any hypothetical load.
        old=response(q["motion"][a,p])
        new=response(z["motion"][a,p,b])
        obj={}
        for tag,forecast,state,mass in (("prior",old,f0,np.broadcast_to(MASS,prob.shape)),
                       ("weights",old,f0,prob),("state",new,f1,np.broadcast_to(MASS,prob.shape)),
                       ("joint",new,f1,prob)):
            estimate=np.einsum("ndwtj,nw->ndtj",forecast,mass)
            rms=np.sqrt(np.mean((estimate-target)**2,2))*1000.
            point=np.einsum("nwj,nw->nj",state,mass)
            y=np.broadcast_to(abs(point[:,None,2]-x[:,None,2]),(n,2))*1000.
            omega=np.broadcast_to(abs(point[:,None,3]-x[:,None,3]),(n,2))
            group=np.column_stack([mass[:,:2],mass[:,2:].sum(1)])
            score=((group-np.eye(3)[b])**2).sum(1)
            nll=-np.log(group[:,b])
            obj[tag]=np.concatenate((rms,y[...,None],omega[...,None],
                np.broadcast_to(np.column_stack([score,nll])[:,None],(n,2,2))),2)
        out.append(obj)
    return {tag:np.stack([fold(np.stack([a[tag][...,j]for a in out],-1))for j in range(8)],-1)
               for tag in out[0]}


def files(k,c):
    f=ROOT/"score"/f"{k}_{c}.npz"
    return f,f.with_suffix(".json")


def compute(k,c):
    assert k in TEST and read(truth.REAL)["source"]==truth.source()
    pre=plan.get(k)
    selected=plan.get(k,c)["choice"]
    real=truth.readout(k,c,False)
    observed=truth.prefix(k,c,False)
    price=real["price"]
    teacher=plant.costs(price,"combined")
    actual=[]
    loads=[]
    forecasts=[]
    for j,name in enumerate(METHODS):
        p=pre["prefix"][:,j]
        current,inc,selection=values(price,p,selected[:,j])
        if name=="active":
            for mode in pred.WAYS:
                q=pred.get(k,mode)
                z=revise.get(k,c,mode)
                v=mechanics(p,selection,observed,real,q,z)
                forecasts.append(np.stack(list(v.values())))
                del q,z
        if name=="reference":
            for key in POINTS:
                assert not current[key].any()
        if name in ("masked","direct_masked"):
            assert (selected[:,j]==selected[:,j,:,:1]).all()
        changed=(abs(real["command"][np.arange(len(p))[:,None,None],p[:,None,None],
                 np.arange(2)[None,:,None],np.arange(5)[None,None,:],selection]-
                 real["command"][:,0,:,:,0])>1.e-7).any(-1)|(p[:,None,None]!=0)
        current["action"]=fold(changed,True)
        current["prepared"]=np.broadcast_to((p!=0)[:,None],(len(p),4))
        actual.append(np.stack(list(current.values()),-1))
        loads.append(np.stack([np.stack([fold((inc[...,i]>1.e-7)),fold(inc[...,i]),fold(inc[...,i].clip(min=0.))],-1)
                               for i in range(12)],-2))
    actual=np.stack(actual)
    upper=[]
    for column in ("value","qualified","gain"):
        info,cap=diagnostic.compare(teacher[column],observed["sensor"])
        field=list(current).index(column)
        for j in range(len(METHODS)):
            p=pre["prefix"][:,j]
            assert (actual[j,:,0,field]<=cap[np.arange(len(p)),p]+1.e-8).all()
        upper.append(np.column_stack(list(info.values())))
    a,r=files(k,c)
    save(a,actual=actual,loads=np.stack(loads),models=np.stack(forecasts),info=np.stack(upper))
    write(r,dict(source=source(),tag=k,case=c,first=sha(FIRST),second=sha(SECOND),truth=sha(truth.REAL),
             measurements=list(current),ceiling=list(info),signals=list(v),output=sha(a)))
    print(k,c,actual[0,:,0,1].mean(),flush=True)


def summarize():
    tables={name:[]for name in NAMES}
    index={}
    for c in CASES:
        raw=[]
        for k in TEST:
            a,r=files(k,c)
            meta=read(r)
            assert meta["source"]==source()and meta["truth"]==sha(truth.REAL)and meta["output"]==sha(a)
            assert meta["measurements"][:7]==list(POINTS)
            index[r.name]=sha(r)
            raw.append(load(a))
        actual,loads,models,info=[np.stack([row[name]for row in raw])for name in ("actual","loads","models","info")]
        assert actual.shape[:4]==(8,17,512,4)
        for z,layer in enumerate(STRATA):
            means=actual[:,:,:,z].mean((0,2))
            for j,m in enumerate(METHODS):
                row=dict(case=c,stratum=layer,policy=m)
                tables["control"].append(dict(**row,parents=4096,**dict(zip(meta["measurements"],means[j],strict=True))))
                for g,k in enumerate(TEST):
                    arr=actual[g,j,:,z].mean(0)
                    tables["group"].append(dict(**row,tag=k,parents=512,**dict(zip(meta["measurements"],arr,strict=True))))
                for h,key in enumerate(plant.sim.COST_NAMES[1:]):
                    v=loads[:,j,:,z,h].mean((0,1))
                    tables["loads"].append(dict(**row,component=key,increased=v[0],average=v[1],positive=v[2]))
            view=lambda m:actual[:,METHODS.index(m),:,z,:7]
            for m in CHECKS:
                if m=="DID_direct":
                    gap=(view("active")-view("masked"))-(view("direct")-view("direct_masked"))
                else:
                    gap=view("active")-view(m)
                center=gap.mean((0,1))
                se=np.sqrt(gap.var(1,ddof=1).sum(0)/512.)/8.
                radius=student.isf(.025/COMPARE,511)*se
                for j,key in enumerate(POINTS):
                    tables["paired"].append(dict(case=c,stratum=layer,against=m,measure=key,parents=4096,
                      groups=8,family=COMPARE,difference=center[j],lower=center[j]-radius[j],upper=center[j]+radius[j],
                      positive=int((gap[...,j]>1.e-10).sum()),negative=int((gap[...,j]<-1.e-10).sum())))
            for j,m in enumerate(pred.WAYS):
                for h,mode in enumerate(meta["signals"]):
                    vals=models[:,j,h,:,z].mean((0,1))
                    fields=(*STATS,"current_angle_mrad","current_omega_rad_s","brier3","logscore")
                    tables["forecast"].append(dict(case=c,stratum=layer,model=m,update=mode,parents=4096,
                         **dict(zip(fields,vals,strict=True))))
        for i,metric in enumerate(("value","qualified","gain")):
            tables["opportunity"].append(dict(case=c,target=metric,parents=4096,
                      **dict(zip(meta["ceiling"],info[:,i].mean((0,1)),strict=True))))
        # Actual joint goal, on the same physical parent and task. Compare choices under each control objective.
        for i,k in enumerate(TEST):
            h=plan.get(k,c)["choice"]
            p=plan.get(k)["prefix"]
            for other in ("direct","angle","probability","state","static","nodiff","noreserve"):
                j=METHODS.index(other)
                different=p[:,0]!=p[:,j]
                after=(h[:,0]!=h[:,j]).any((1,2))
                tables["modes"].append(dict(case=c,tag=k,against=other,parents=512,first=int(different.sum()),
                      second=int(after.sum()),any=int((different|after).sum())))
    assert len(tables["paired"])==COMPARE and len(tables["control"])==136 and len(tables["group"])==1088
    assert len(tables["loads"])==1632 and len(tables["forecast"])==64
    for k,rows in tables.items():
        export(R/f"elastic_{k}.csv",rows)
    select=lambda a,b:next(x for x in tables["paired"]if x["case"]=="nominal"and x["stratum"]=="mixture"
                                and x["against"]==a and x["measure"]==b)
    count=sum(int(q["different"])for q in table(R/"elastic_first_choices.csv"))
    tests=dict(changed=count>409.6,net=bool(select("direct","qualified")["lower"]>0),
          information=bool(select("DID_direct","qualified")["lower"]>0),
          burden=bool(select("direct","bad")["upper"]<=0),harm=bool(select("direct","harm")["upper"]<=0))
    write(RESULT,dict(source=source(),first=sha(FIRST),second=sha(SECOND),future=sha(truth.REAL),
         observed=count,requirements=tests,passed=all(tests.values()),files=index,comparisons=COMPARE))
    print(count,tests,flush=True)


def pilot():
    # The fixture uses legal locked networks, only the old 64-parent pilot simulation.
    learn.setup()
    a=plan.initial(PILOT)
    answer=plan.reply(PILOT,"nominal",a)
    gold=truth.readout(PILOT,"nominal",False)
    hist=truth.prefix(PILOT,"nominal",False)
    original=plant.costs(gold["price"],"combined")
    upper,cap=diagnostic.compare(original["qualified"],hist["sensor"])
    worst=0.
    for col,m in enumerate(METHODS):
        p=a["prefix"][:,col]
        x,inc,choice=values(gold["price"],p,answer[:,col])
        assert inc.shape==(64,2,5,12) and (x["qualified"][:,0]<=cap[np.arange(64),p]+1.e-9).all()
        for i in range(64):
            for j,key in enumerate(POINTS):
                expected=[]
                for d0 in (0,1):
                    s=[original[key][i,p[i],d0,w,choice[i,d0,w]] for w in range(5)]
                    mode=max if key in ("bad","harm")else np.mean
                    expected.append([mode(s[:2]),mode(s[2:4]),s[4]])
                z=np.mean(expected,0)
                v=np.r_[z@np.array([.5,.25,.25]),z]
                worst=max(worst,float(abs(v-x[key][i]).max()))
        if m=="active":
            scores=mechanics(p,choice,hist,gold,pred.get(PILOT),revise.get(PILOT,"nominal","arrival"))
            assert all(v.shape==(64,4,8)and np.isfinite(v).all()for v in scores.values())
    assert worst<1.e-10
    write(CHECK,dict(source=source(),parents=64,roles=len(METHODS),error=worst,terms=17*64*7*4))
    print("worst",worst,flush=True)


def graph():
    deps=[]
    for k,c in truth.FULL:
        key=k+"_"+c
        deps.append(key)
        yield job(key,["elastic_score39.py","compute",k,c],files(k,c),
                 inputs=[CHECK,FIRST,SECOND,truth.REAL,revise.HELD],sources=STATIC)
    yield job("summary",["elastic_score39.py","summarize"],[RESULT,*[R/f"elastic_{n}.csv"for n in NAMES]],
             inputs=[truth.REAL,SECOND,CHECK],deps=deps,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("elasticscore",graph(),dict(cpu=5,gpu=1),check="--check"in sys.argv)
    else:
        {"pilot":pilot,"compute":compute,"summarize":summarize}[cmd](*sys.argv[2:])
