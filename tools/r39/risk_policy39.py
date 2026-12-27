"""Pick one calibration setting before inspecting fresh prefixes. Reuse the exact frozen AB14 replies."""
from base39 import *
from itertools import product
from jobs39 import job,run
import risk_learn39 as learn
from risk_learn39 import records,old,DEV,EXAM,ROOT,R,CONDITIONS,score,FIELDS
from risk_data39 import FIRST,FINAL,NEXT,CALIBRATION,TRUTH,FORECAST
from scipy.stats import t as student

GRID=list(product((.5,1.,2.),(0.,.5,1.,2.),(-.03,0.,.03,1.)))
METHODS=("active","direct","old_direct","old_active","natural","noguard_F","noguard_D","bare","penalty")
CHECKS=(*METHODS[1:],"masked","DID_direct")
assert len(GRID)==48 and len(CHECKS)==10
STATIC=[Path(m.__file__)for m in (learn,records,score,old)]
PICK=ROOT/"decision/selected.json"
CHECK=R/"risk_pick_pilot.json"
OUTCOME=R/"risk_results.json"


def source():
    return {**learn.source(),**signed(__file__,*STATIC)}


def benefits(k):
    f=ROOT/"decision"/(k+".npz")
    assert read(learn.PREDICTED)["files"][k]==sha(f)
    return load(f)


def choose(x,policy):
    assert x.shape[1:]==(7,2,6)
    risk,penalty,limit=policy
    i=np.arange(len(x))
    utility=x[...,0]-risk*x[...,2]-.5*x[...,3]-penalty*x[...,5]
    direct=utility[:,:,1].argmax(1)
    admit=x[:,:,0,2]<=x[i,direct,0,2,None]+limit
    admit[i,direct]=True
    action=np.where(admit,utility[:,:,0],-np.inf).argmax(1)
    extra=utility[i,action,0]-utility[i,direct,0]
    active=np.where(extra>.01,action,direct)
    assert admit[i,active].all()
    return active,direct


def prefixes(x,a,params):
    risk,penalty,limit=params
    z=x["full"]
    active,direct=choose(z,params)
    lo=a["direct"]-penalty*z[:,:,0,5]
    hi=a["informed"]-penalty*z[:,:,0,5]
    i=np.arange(len(z))
    re=lo.argmax(1)
    alt=hi.argmax(1)
    penalized=np.where(hi[i,alt]-hi[i,re]>.01,alt,re)
    y=dict(active=active,direct=direct,old_direct=a["choice"][:,1],old_active=a["choice"][:,0],
        natural=np.zeros(len(z),int),noguard_F=choose(z,(risk,0.,limit))[0],
        noguard_D=choose(z,(risk,penalty,1.))[0],bare=choose(x["bare"],params)[0],penalty=penalized)
    assert tuple(y)==METHODS and all(v.shape==(len(z),)and(v>=0).all()and(v<7).all()for v in y.values())
    return y


def inspect_dev(a,x,y,params,number):
    p,d=choose(x,params)
    old_direct=a[:,1]
    j=np.arange(len(p))
    move=lambda k:y[j,k,0]
    first,second,third=move(p),move(d),move(old_direct)
    diff=first-second
    other=first-third
    dd=(first-y[j,p,1])-(second-y[j,d,1])
    net,prior=diff.mean(0),other.mean(0)
    minimum=min(net[0],prior[0])
    U=min(net[4],prior[4])
    count=(p!=d).mean()
    tests=[count>.1,minimum>0.,dd[:,0].mean()>0.,max(net[2],prior[2])<=0.,max(net[3],prior[3])<=0.]
    record=dict(index=number,risk=params[0],fallback=params[1],limit=params[2],n=len(j),different=count,
                criteria=int(sum(tests)),dQ=net[0],old_dQ=prior[0],DID=dd[:,0].mean(),dD=net[2],old_dD=prior[2],
                dH=net[3],old_dH=prior[3],dU=net[4],old_dU=prior[4],minimum_Q=minimum,minimum_U=U)
    return record


def tune():
    # All parameters are selected on the stated early-change calibration parents only.
    choices=[]
    x=[]
    y=[]
    for k in DEV:
        _,a=records.preview(k)
        choices.append(a["choice"])
        x.append(benefits(k)["full"])
        y.append(learn.consequences(records.outcomes(k,"early"),a,records.response(k,"early")))
    a,x,y=map(np.concatenate,(choices,x,y))
    assert len(x)==2048
    rows=[inspect_dev(a,x,y,h,i)for i,h in enumerate(GRID)]
    compare=lambda k:(rows[k]["criteria"],rows[k]["minimum_Q"],rows[k]["minimum_U"],-k)
    select=max(range(len(rows)),key=compare)
    export(R/"risk_grid.csv",rows)
    write(PICK,dict(source=source(),dev=sha(CALIBRATION),pred=sha(learn.PREDICTED),
              choice=list(GRID[select]),number=select,grid=sha(R/"risk_grid.csv")))
    print(rows[select],flush=True)


def first():
    chosen=read(PICK)
    assert chosen["source"]==source()and chosen["grid"]==sha(R/"risk_grid.csv")
    registry={}
    decisions=[]
    for k in EXAM:
        _,a=records.preview(k)
        y=prefixes(benefits(k),a,chosen["choice"])
        f=ROOT/"decision"/(k+"_action.npz")
        save(f,**y)
        registry[k]=sha(f)
        decisions.append(dict(group=k,parents=len(y["active"]),different=int((y["active"]!=y["direct"]).sum()),
                 **{n:int((y[n]!=0).sum())for n in METHODS}))
    export(R/"risk_choices.csv",decisions)
    write(FIRST,dict(source=source(),choice=sha(PICK),forecast=sha(FORECAST),groups=registry,
               estimated=sha(learn.PREDICTED),summary=sha(R/"risk_choices.csv")))
    print(sum(r["different"]for r in decisions),flush=True)


def before(k):
    f=ROOT/"decision"/(k+"_action.npz")
    assert read(FIRST)["groups"][k]==sha(f)
    return load(f)


def issued(a,b,plans):
    # Prefix and answer lookup. The only difference between the methods is the prefix, except explicit masks.
    i=np.arange(len(a["choice"]))
    selected={}
    for tag,p in plans.items():
        j=b["selected"][i,p]
        selected[tag]=j
        if tag in ("direct","active"):
            selected[tag+"_masked"]=np.broadcast_to(a["masked"][i,p,:,None],j.shape)
    return selected


def after(k,c):
    f=ROOT/"answer"/f"{k}_{c}.npz"
    assert read(FINAL)["groups"][k+"_"+c]==sha(f)
    return load(f)


def second():
    items={}
    for k in EXAM:
        q,a=records.preview(k)
        plans=before(k)
        for c in CONDITIONS:
            reply=records.response(k,c)
            answers=issued(a,reply,plans)
            f=ROOT/"answer"/f"{k}_{c}.npz"
            save(f,**answers)
            items[k+"_"+c]=sha(f)
        assert items[k+"_late"]==items[k+"_none"]
    write(FINAL,dict(source=source(),first=sha(FIRST),received=sha(NEXT),groups=items))
    print(len(items),flush=True)


def result(price,p,y):
    n=len(price)
    ids=np.arange(n)[:,None,None],p[:,None,None],np.arange(2)[None,:,None],np.arange(2)[None,None,:],y
    change=price[ids]-price[:,0,:,:,0]
    gain=-change[...,0]
    bad=(change[...,1:]>1.e-7).any(-1)
    harm=gain< -1.e-7
    good=np.where(bad,0.,gain)
    value=good-.5*bad-.5*harm
    all_actions=price[np.arange(n),p]-price[:,0,:,:,:1]
    impossible=(all_actions[...,1:]>1.e-7).any(-1).all(-1)
    assert not(impossible&~bad).any()
    mean=lambda x:x.mean((1,2))
    event=lambda x:x.any(2).mean(1)
    return np.stack([mean(good),mean(gain),event(bad),event(harm),mean(value),event(impossible),mean(bad),
        mean(price[ids][...,0]),mean(price[ids][...,9]),mean(price[ids][...,11]),
        mean(.56*price[ids][...,10]**2)],-1)


def report():
    means=[]
    cells=[]
    pairs=[]
    cols=(*FIELDS,"arm_D","track_mrad","grid_peak_A","grid_peak_Nm","dose_A2s")
    for c in CONDITIONS:
        per={}
        for k in EXAM:
            prepared=before(k)
            ans=after(k,c)
            price=records.outcomes(k,c)
            _,a=records.preview(k)
            b=records.response(k,c)
            all0=learn.consequences(price,a,b)
            for label,y in ans.items():
                tag=label.removesuffix("_masked")
                p=prepared[tag]
                raw=result(price,p,y)
                np.testing.assert_allclose(raw[:,:6],all0[np.arange(len(p)),p,int(tag!=label)],rtol=0.,atol=1.e-10)
                per.setdefault(label,[]).append(raw)
                cells.append(dict(condition=c,method=label,tag=k,parents=512,**dict(zip(cols,raw.mean(0),strict=True))))
        values={k:np.stack(y)for k,y in per.items()}
        for m,y in values.items():
            assert y.shape==(8,512,len(cols))
            means.append(dict(condition=c,method=m,parents=4096,**dict(zip(cols,y.mean((0,1)),strict=True))))
        for other in CHECKS:
            delta=values["active"]-values[other if other!="masked"else"active_masked"]if other!="DID_direct"else(
                   (values["active"]-values["active_masked"])-(values["direct"]-values["direct_masked"]))
            center=delta.mean((0,1))
            half=student.isf(.025/200.,511)*np.sqrt(delta.var(1,ddof=1).sum(0)/512)/8.
            for j,key in enumerate(FIELDS[:5]):
                pairs.append(dict(condition=c,against=other,measure=key,parents=4096,groups=8,family=200,
                     difference=center[j],lower=center[j]-half[j],upper=center[j]+half[j],
                     positive=int((delta[...,j]>1.e-10).sum()),negative=int((delta[...,j]<-1.e-10).sum())))
    assert len(pairs)==200 and len(means)==44 and len(cells)==352
    both=lambda opponent,metric:next(x for x in pairs if x["condition"]=="early"and x["against"]==opponent
                                      and x["measure"]==metric)
    tests={}
    for name in ("direct","old_direct"):
        for measure in ("Q","D","H"):
            v=both(name,measure)
            tests[name+"_"+measure]=bool(v["lower"]>0 if measure=="Q"else v["upper"]<=0)
    tests["DID"]=bool(both("DID_direct","Q")["lower"]>0)
    count=sum(int(v["different"])for v in table(R/"risk_choices.csv"))
    tests["changed"]=count>409.6
    for tag,v in (("cells",cells),("means",means),("pairs",pairs)):
        export(R/f"risk_{tag}.csv",v)
    write(OUTCOME,dict(source=source(),tests=tests,count=count,conditions=len(CONDITIONS),passed=all(tests.values()),
                   params=read(PICK)["choice"],actions=sha(FINAL),truth=sha(TRUTH)))
    print(tests,count,flush=True)


def pilot():
    k=DEV[0]
    vals=benefits(k)
    _,a=records.preview(k)
    y=records.response(k,"early")
    price=records.outcomes(k,"early")
    base=learn.consequences(price,a,y)
    same=0
    for params in (GRID[0],GRID[-1],GRID[27]):
        p=prefixes(vals,a,params)
        ids=issued(a,y,p)
        for label,z in ids.items():
            tag=label.removesuffix("_masked")
            q=result(price,p[tag],z)
            np.testing.assert_allclose(q[:,:6],base[np.arange(len(q)),p[tag],int(tag!=label)],atol=1.e-10,rtol=0.)
            same+=len(q)
    assert len(GRID)==48 and len(CHECKS)==10
    write(CHECK,dict(source=source(),dev=sha(CALIBRATION),plans=sha(learn.PREDICTED),rows=same))
    print(same,flush=True)


def graph(stage):
    if stage=="first":
        yield job("tune",["risk_policy39.py","tune"],[PICK,R/"risk_grid.csv"],sources=STATIC,
                  inputs=[CHECK,learn.PREDICTED,CALIBRATION])
        yield job("first",["risk_policy39.py","first"],[FIRST,R/"risk_choices.csv",
                 *[ROOT/"decision"/(k+"_action.npz")for k in EXAM]],deps=["tune"],sources=STATIC,
                  inputs=[learn.PREDICTED,FORECAST])
    elif stage=="second":
        yield job("second",["risk_policy39.py","second"],[FINAL,
                 *[ROOT/"answer"/f"{k}_{c}.npz"for k in EXAM for c in CONDITIONS]],sources=STATIC,inputs=[FIRST,NEXT])
    else:
        assert stage=="score"
        yield job("score",["risk_policy39.py","score"],[OUTCOME,*[R/f"risk_{k}.csv"for k in ("cells","means","pairs")]],
                   inputs=[FIRST,FINAL,TRUTH],sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        assert read(CHECK)["source"]==source()
        run("risk"+sys.argv[2],graph(sys.argv[2]),dict(cpu=2,gpu=1),check="--check"in sys.argv)
    else:
        {"pilot":pilot,"tune":tune,"first":first,"second":second,"score":report}[op]()
