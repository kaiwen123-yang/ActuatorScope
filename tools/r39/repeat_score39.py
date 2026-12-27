"""One fixed-sample repeat. Root clusters stay together across conditions, algorithms and paired arms."""
from base39 import *
from scipy.stats import t as student
from jobs39 import job,run
import repeat_decide39 as frozen
import admission_evaluate39 as reference
from repeat_decide39 import B,METHODS,data,ROOT,R,policy
from repeat_data39 import KINDS,GROUPS,LEVELS,SETS,KEY,GROUP
from arrival_truth39 import actual,menu,sim,audit

FIELDS=reference.CORE
MEASURES=("external_mae_Nm","estimate_mrad","trajectory_mrad","shaft_Nm","action_effect_Nm",
          "interaction_Nm","zero_Nm","predicted_peak_mNm")
CHECK=R/"repeat_check.json"
PILOT=R/"repeat_truth_pilot.json"
ANCHORS=[Path(v.__file__)for v in (frozen,data,reference,policy,policy.truth)]


def source():
    return {**frozen.source(),**reference.source(),**signed(__file__,*ANCHORS)}


def paths(k):
    return ROOT/"scores"/(k+".npz"),ROOT/"scores"/(k+".json")


def batch(tag):
    x=frozen.get(tag)
    v=data.get(tag)
    h=data.get(tag,True)
    spec=KINDS[KEY[tag]]
    ref=v["ref"].astype("d")
    n=len(ref)//2
    args=spec,h["params"],168,h["state"],v["cmd"][:,1,-1],v["packet"][:,1,-1],ref,h["noise"],menu()
    traj=actual(*args)
    cost=sim.costs(traj,ref,h["past"])
    errors=max(float(abs(cost[:,j]-audit.recompute(traj[:,j],h["past"],ref)).max())for j in range(17))
    assert errors<1.e-9
    inactive=(h["extra"]==0.)
    np.testing.assert_array_equal(traj[::2][inactive],traj[1::2][inactive])
    orders=(abs(traj[...,0]-traj[:,:1,:,0])>sim.EPS).any(-1)
    truth={"orders":orders[None],"cost":cost[None]}
    indices=x["decision"].astype(int)
    assert indices.shape==(21,2*n)
    metric=[]
    charge=[]
    for q in indices:
        a,b,c,e,meta=reference.effect(truth,q,0)
        risk=(e>sim.EPS).any(-1)
        diff=cost[np.arange(2*n),q]-cost[:,0]
        np.testing.assert_allclose(a[:,0],np.where(risk,0.,-diff[:,0]).reshape(n,2).mean(1),atol=1.e-10)
        np.testing.assert_array_equal(c,orders[np.arange(2*n),q].reshape(n,2).any(1))
        swaps=(q!=indices[0]).reshape(n,2).any(1)
        metric.append(np.column_stack((a,b,swaps,(-diff[:,0]).reshape(n,2).min(1))))
        charge.append(np.stack([(e>sim.EPS).sum(0),e.sum(0),e.max(0)]))
    physical=[]
    target=traj[...,4:6].astype("f").astype("d")
    arm=~inactive
    ext=abs(h["params"][:,23])*h["params"][:,31]
    angle=h["state"][:,2]
    def avg(v):
        return v.reshape(n,2).mean(1)
    def rms(v):
        return np.mean(v*v,axis=(1,2))**.5
    delta=target[:,1:,:,1]-target[:,:1,:,1]
    zero=rms(delta[::2]-delta[1::2])
    for j,m in enumerate(B):
        y=x["motion"][j].astype("d")
        e=y-target
        shift=e[:,1:,:,1]-e[:,:1,:,1]
        # Peak below is only the forecast's maximum at the 50 Hz sample grid.
        peak=1000.*abs(y[...,1]).max((1,2))
        z=np.column_stack((avg(abs(x["force"][j]-ext)),avg(abs(x["angle"][j]-angle))*1.e3,
              avg(rms(e[...,0]))*1.e3,avg(rms(e[...,1])),avg(rms(shift)),
              rms(shift[::2]-shift[1::2]),zero,avg(peak)))
        physical.append(z)
    assert arm.sum()==7*n//8
    return dict(metrics=np.stack(metric),bills=np.stack(charge),forecasts=np.stack(physical),
                valid=arm,gap=np.array([errors]))


def score(k):
    seal=sha(frozen.SEAL)
    assert k in GROUPS and read(frozen.SEAL)["source"]==frozen.source()
    outcomes=[]
    for tag in SETS[k]:
        outcomes.append(batch(tag))
        print(tag,flush=True)
    a,r=paths(k)
    assert sha(frozen.SEAL)==seal
    save(a,**{name:np.stack([q[name]for q in outcomes])for name in outcomes[0]})
    write(r,dict(source=source(),decisions=seal,data=sha(a),group=k))


def evaluate_vectors(x,group,method,case,seed):
    a=x[:,5].astype(bool)
    trigger=x[:,4].astype(bool)
    result=reference.event(a,trigger,.05/1920.)
    if method=="signed":
        for k in ("log_e","level","required","accepted","lower"):
            result[k]=""
    return dict(group=group,program=data.u.KINDS[group%4],seed=seed,condition=case,method=method,
        **result,**dict(zip(FIELDS,x[:,:5].mean(0),strict=True)),difference=x[:,6].mean(),worst_mrad=x[:,7].min())


def summary():
    main=[]
    split=[]
    sensors=[]
    bills=[]
    tasks=[]
    guards={}
    episodes=0
    maxgap=0.
    for g in range(8):
        keys=[k for k in GROUPS if GROUP[k]==g]
        assert len(keys)==4
        trials=[]
        for k in keys:
            a,r=paths(k)
            assert read(r)==dict(source=source(),decisions=sha(frozen.SEAL),data=sha(a),group=k)
            q=load(a)
            assert q["metrics"].shape==(6,21,512,8)
            maxgap=max(maxgap,float(q["gap"].max()))
            trials.append(q)
            episodes+=6*512*2*17
            for j,c in enumerate(LEVELS):
                for i,m in enumerate(METHODS):
                    split.append(evaluate_vectors(q["metrics"][j,i],g,m,c,data.SEEDS0[k]))
        values=np.concatenate([q["metrics"] for q in trials],axis=2)
        forecasts=np.concatenate([q["forecasts"]for q in trials],axis=2)
        valid=np.concatenate([q["valid"]for q in trials],axis=1)
        accounting=np.stack([q["bills"]for q in trials])
        assert values.shape==(6,21,2048,8)and forecasts.shape==(6,15,2048,len(MEASURES))
        assert (valid==valid[:1]).all() and valid[0].sum()==1792
        tasks.append(values[:,:,:,:5])
        for j,c in enumerate(LEVELS):
            for i,m in enumerate(METHODS):
                main.append(evaluate_vectors(values[j,i],g,m,c,"four"))
                charges=accounting[:,j,i]
                bills.append(np.stack([charges[:,0].sum(0),charges[:,1].sum(0),charges[:,2].max(0)]))
                if m in B:
                    val=forecasts[j,B.index(m)][valid[j]].mean(0)
                    sensors.append(dict(group=g,program=data.u.KINDS[g%4],condition=c,method=m,
                            parents=int(valid[j].sum()),**dict(zip(MEASURES,val,strict=True))))
    billed=np.stack(bills).reshape(8,6,21,3,12)
    cube=np.stack(tasks)
    assert cube.shape==(8,6,21,2048,5)
    means=[]
    changes=[]
    physical=[]
    loads=[]
    for j,c in enumerate(LEVELS):
        for i,m in enumerate(METHODS):
            h=[q for q in main if q["method"]==m and q["condition"]==c]
            assert len(h)==8 and sum(q["parents"]for q in h)==16384
            n=sum(q["triggers"]for q in h)
            y=sum(q["failures"]for q in h)
            p=sum(q["accepted"]for q in h)if m!="signed"else ""
            means.append(dict(method=m,condition=c,parents=16384,passed=p,failed=y,triggered=n,
                        conditional=y/n if n else "",worst_rate=max([float(v["risk"])for v in h if v["risk"]!=""]or [0.]),
                        **dict(zip(FIELDS,cube[:,j,i].mean((0,1)),strict=True)),
                        different_action=np.mean([q["difference"]for q in h]),minimum=min(q["worst_mrad"]for q in h)))
            if i:
                diff=cube[:,j,0]-cube[:,j,i]
                mean=diff.mean((0,1))
                half=np.sqrt(diff.var(1,ddof=1).sum(0)/2048)/8.*student.isf(.025/600,2047)
                for l,name in enumerate(FIELDS):
                    changes.append(dict(condition=c,against=m,measure=name,parents=16384,
                           change=mean[l],lower=mean[l]-half[l],upper=mean[l]+half[l],family=600))
            for b,name in enumerate(sim.COST_NAMES[1:]):
                x=billed[:,j,i,:,b]
                loads.append(dict(condition=c,method=m,measure=name,arms=32768,
                        increases=int(x[:,0].sum()),mean=x[:,1].sum()/32768,maximum=x[:,2].max()))
            if m in B:
                q=[v for v in sensors if v["method"]==m and v["condition"]==c]
                assert len(q)==8
                physical.append(dict(method=m,condition=c,parents=14336,
                            **{key:np.mean([v[key]for v in q])for key in MEASURES}))
        export(R/f"repeat_{c}.csv",[x for x in split if x["condition"]==c])
    for name in policy.POLICIES:
        tests=[v for v in main if v["method"]==name]
        assert len(tests)==48
        guards[name]=sum(v["accepted"]for v in tests)
    assert len(main)==1008 and len(split)==4032 and len(changes)==600 and episodes==3342336
    for name,v in (("gates",main),("summary",means),("pairs",changes),("forecasts",physical),
                   ("physical",sensors),("burdens",loads)):
        export(R/f"repeat_{name}.csv",v)
    write(CHECK,dict(source=source(),counts=guards,lock=sha(frozen.SEAL),samples=episodes,
         parents=16384,positive=14336,confidence=1920,max_repeat=maxgap,
         files={k:sha(paths(k)[1])for k in GROUPS}))
    print(guards,maxgap,flush=True)


def graph():
    deps=[PILOT,frozen.SEAL]
    for k in GROUPS:
        yield job(k,["repeat_score39.py","score",k],paths(k),sources=ANCHORS,inputs=deps)
    names=(*LEVELS,"gates","summary","pairs","forecasts","physical","burdens")
    yield job("summary",["repeat_score39.py","summary"],[CHECK,*[R/f"repeat_{k}.csv"for k in names]],
             deps=GROUPS,sources=ANCHORS,inputs=deps)


def test():
    result=batch(data.PILOT_TAG)
    assert result["metrics"].shape==(21,64,8)
    assert result["forecasts"].shape==(15,64,len(MEASURES))
    assert result["valid"].sum()==56
    write(PILOT,dict(source=source(),prior=sha(frozen.CHECK),trajectory=float(result["gap"].max())))
    print("pilot",result["metrics"].shape,result["gap"],flush=True)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="queue":
        run("repeatscore",graph(),dict(cpu=7,gpu=1),check="--check"in sys.argv)
    elif arg=="score":
        score(sys.argv[2])
    else:
        {"test":test,"summary":summary}[arg]()
