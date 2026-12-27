"""Plan before the cue and issue one feedback schedule conditional only on that cue and own packets."""
from base39 import *
import phase_learn39 as train
import prepare_choice39 as policy
from prepare_learn39 import estimate as apply
from phase_learn39 import pred,d,sim,TRAIN,CAL,PILOT,ROOT,R,ROUTES,VARIANTS,data
from phase_data39 import CASES,TEST,MEMBERS,FIRST,AFTER,CONDITIONS
from prepare_choice39 import BINS,information,channel,value_matrix,response,LIMIT
from jobs39 import job,run

CHOICES=policy.FIRST
PRIOR=ROOT/"before/channel.json"
MATH=R/"phase_policy_v2_pilot.json"
STATIC=[Path(q.__file__)for q in (train,pred,d,sim,policy,data)]


def source():
    return {**train.source(),**signed(__file__,*STATIC)}


def estimates(v,q,sensor,nets,name):
    return apply(nets,train.evidence(v,q,sensor,name),"signal")[...,0]


def models(kind,name,m):
    return [train.readout(kind,name,m,s)for s in SEEDS]


def calibrate():
    train.setup()
    results={}
    totals=[]
    for name,m in ROUTES:
        classifier=models("signal",name,m)
        rows=[]
        for k in CAL:
            z=estimates(data.get(k),pred.get(k,name,m),sim.prefix(k,name,"early"),classifier,name)
            rows.append(z)
        hist,law=channel(np.concatenate(rows))
        assert (hist.sum(-1)==2048).all()
        results[name+"_"+m]=dict(law=law.tolist(),counts=hist.tolist())
        for p in range(7):
            totals.append(dict(version=name,model=m,prefix=p,amplitude_rad=data.pulse(name)[p,2],
                n=2048,information_nats=information(law)[p],
                prior_error=.5*np.minimum(law[p,0],law[p,1]).sum(),
                second_class_wins=int((law[p,1]>law[p,0]).sum())))
    assert results["lead_arrival"]==results["local_arrival"]
    export(R/"phase_channels.csv",totals)
    write(PRIOR,dict(source=source(),calibration=results,training=sha(train.LOCK),bins=BINS.tolist(),
                     table=sha(R/"phase_channels.csv"),subjects=2048))
    print(len(totals),flush=True)


def calibrated(name,m):
    info=read(PRIOR)
    assert info["source"]==source()and info["training"]==sha(train.LOCK)
    return np.asarray(info["calibration"][name+"_"+train.parent(m)]["law"])


def files(k,name,c=None):
    f=ROOT/("before"if c is None else"after")/((k+"_"+name if c is None else sim.key(k,name,c))+".npz")
    return f,f.with_suffix(".json")


def plan(values,name,law):
    assert values.shape[1:]==(7,2,2,17,4)
    if name=="local":
        np.testing.assert_array_equal(values[...,0,:],values[...,1,:])
    # G,Q,D,L all have exactly zero contrast for the zero prefix, zero suffix reference.
    utility=values[...,1]-.5*(values[...,2]+values[...,3])
    utility[:,0,:,:,0]=0.
    if name=="local":
        utility[:,0,:,:,1]=0.
    obj=value_matrix(utility,law)
    if name=="local":
        assert not(obj["masked"]==1).any()and not(obj["answer"]==1).any()
    return obj


def decision(k,name):
    assert k in TEST
    train.setup()
    v=data.get(k)
    out={}
    for m in MEMBERS[name]:
        pred0=pred.get(k,name,train.parent(m))
        x=train.value(v,pred0,m,name)
        scores=apply(models("value",name,m),x,"value")
        obj=plan(scores,name,calibrated(name,m))
        out.update({m+"_"+p:u for p,u in obj.items()})
    f,r=files(k,name)
    save(f,**out)
    write(r,dict(source=source(),version=name,group=k,channel=sha(PRIOR),price=sha(train.LOCK),
            prediction=sha(pred.LOCK),actions=sha(f)))
    print(k,name,int((out["arrival_choice"][:,0]!=out["arrival_choice"][:,1]).sum()),flush=True)


def first():
    registry={}
    for k in TEST:
        registry[k]={}
        for name in CASES:
            f,r=files(k,name)
            assert read(r)==dict(source=source(),version=name,group=k,channel=sha(PRIOR),price=sha(train.LOCK),
                prediction=sha(pred.LOCK),actions=sha(f))
            registry[k][name]=sha(r)
    write(FIRST,dict(source=source(),groups=registry,channel=sha(PRIOR),prediction=sha(pred.LOCK)))


def unpack(f,name):
    a=load(f)
    return {m:{key[len(m)+1:]:v for key,v in a.items()if key.startswith(m+"_")}for m in MEMBERS[name]}


def before(k,name):
    f,r=files(k,name)
    assert read(FIRST)["groups"][k][name]==sha(r)and read(r)["actions"]==sha(f)
    return unpack(f,name)


def answer(k,name):
    train.setup()
    v=data.get(k)
    decisions=before(k,name)
    bags={c:{}for c in CONDITIONS}
    for m in pred.model.VARIANTS:
        if (name,m)not in ROUTES:
            continue
        predictor=models("signal",name,m)
        q=pred.get(k,name,m)
        law=calibrated(name,m)
        for c in CONDITIONS:
            sensor=sim.prefix(k,name,c)
            scores=estimates(v,q,sensor,predictor,name)
            identical=(sensor[:,:,0]==sensor[:,:,1]).all((2,3))
            np.testing.assert_array_equal(scores[:,:,0][identical],scores[:,:,1][identical])
            for a in (m0 for m0 in MEMBERS[name]if train.parent(m0)==m):
                moves=response(scores,law,decisions[a])
                j=moves["selected"].transpose(0,1,3,2)
                np.testing.assert_array_equal(j[:,:,0][identical],j[:,:,1][identical])
                bags[c].update({a+"_"+x:y for x,y in moves.items()})
            if c in ("late","none"):
                assert identical.all()
    for c in CONDITIONS:
        f,r=files(k,name,c)
        save(f,**bags[c])
        write(r,dict(source=source(),group=k,version=name,case=c,first=sha(FIRST),
                 sensor=sha(sim.files(k,name,c,"body")[1]),actions=sha(f)))
    assert sha(files(k,name,"late")[0])==sha(files(k,name,"none")[0])
    print(k,name,len(bags),flush=True)


def second():
    registry={}
    for k,name,c in sim.ACTIVE:
        f,r=files(k,name,c)
        assert read(r)==dict(source=source(),group=k,version=name,case=c,first=sha(FIRST),
            sensor=sha(sim.files(k,name,c,"body")[1]),actions=sha(f))
        registry[sim.key(k,name,c)]=sha(r)
    write(AFTER,dict(source=source(),groups=registry,first=sha(FIRST),received=sha(sim.RECEIVED)))


def after(k,name,c):
    f,r=files(k,name,c)
    assert read(AFTER)["groups"][sim.key(k,name,c)]==sha(r)and read(r)["actions"]==sha(f)
    return unpack(f,name)


def test():
    rng=np.random.default_rng(393046)
    utility=rng.normal(size=(64,7,2,2,17))
    _,law=channel(rng.uniform(0.,1.,(812,7,2)))
    x=value_matrix(utility,law)
    expected=np.zeros((64,7))
    for p in range(7):
        for w in range(8):
            for t in range(2):
                expected[:,p]+=.25*sum(utility[:,p,t,z]*law[p,z,w] for z in range(2)).max(1)
    np.testing.assert_allclose(expected,x["informed"],atol=1.e-12)
    zero=value_matrix(utility,np.full((7,2,8),1./8.))
    np.testing.assert_allclose(zero["direct"],zero["informed"],atol=1.e-12)
    # No lookahead into the particular task sign. Both row orderings have the same predecision.
    perm=value_matrix(utility[:,:,::-1],law)
    np.testing.assert_array_equal(perm["choice"],x["choice"])
    scores=rng.random((64,7,2))
    y=response(scores,law,x)
    for i in range(64):
        for p in range(7):
            for w in (0,1):
                l=np.searchsorted(BINS,scores[i,p,w],side="right")
                for task in (0,1):
                    wanted=np.argmax(law[p,0,l]*utility[i,p,task,0]+law[p,1,l]*utility[i,p,task,1])
                    assert y["selected"][i,p,task,w]==wanted
    # Index 1 is an available, distinct action in three versions and cannot be suppressed.
    v=np.zeros((64,7,2,2,17,4))
    v[:,0,:,:,1,1]=3.
    for name in ("lead","pulse","delay"):
        obj=plan(v,name,law)
        assert (obj["masked"][:,0]==1).all()and(obj["answer"][:,0]==1).all()
    v[:,0,:,:,0,1]=3.
    assert not plan(v,"local",law)["informed"].any()
    # Partial final tiles use the signed original readout, including its explicit functional.pad import.
    train.setup()
    for kind,width in (("signal",185),("value",152)):
        t=train.t
        f=train.build(kind).cuda().eval()
        sample=rng.standard_normal((4097,width)).astype("f")
        single=[(f,t.zeros(width,device="cuda"),t.ones(width,device="cuda"))]
        a=apply(single,sample,kind)
        b=np.concatenate([apply(single,sample[:4096],kind),apply(single,sample[4096:],kind)])
        np.testing.assert_array_equal(a,b)
        assert np.isfinite(a).all()
    write(MATH,dict(source=source(),partial_tiles=[4096,1],parents=64,posterior_choices=64*7*2*2,
          error=float(abs(expected-x["informed"]).max()),hidden_sign=True))
    print("posterior decisions",64*7*2*2,flush=True)


def graph(stage):
    jobs=[(k,name)for k in TEST for name in CASES]
    deps=[k+"_"+name for k,name in jobs]
    if stage=="first":
        yield job("calibrate",["phase_policy39.py","calibrate"],[PRIOR,R/"phase_channels.csv"],
              sources=STATIC,inputs=[train.LOCK,sim.TRAINED],pool="gpu")
        for k,name in jobs:
            yield job(k+"_"+name,["phase_policy39.py","decision",k,name],files(k,name),deps=["calibrate"],
                 inputs=[train.LOCK,pred.LOCK,MATH],pool="gpu",sources=STATIC)
        yield job("first",["phase_policy39.py","first"],[FIRST],deps=deps,sources=STATIC)
    else:
        for k,name in jobs:
            yield job(k+"_"+name,["phase_policy39.py","respond",k,name],
                   [p for c in CONDITIONS for p in files(k,name,c)],
                   inputs=[FIRST,sim.RECEIVED],sources=STATIC,pool="gpu")
        yield job("second",["phase_policy39.py","second"],[AFTER],deps=deps,sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        stage=sys.argv[2]
        assert stage in ("first","second")and read(MATH)["source"]==source()
        run("phasefirst2"if stage=="first"else"phasesecond",graph(stage),dict(cpu=2,gpu=4),reserve=20300,check="--check"in sys.argv)
    elif op=="decision":
        decision(sys.argv[2],sys.argv[3])
    elif op=="respond":
        answer(sys.argv[2],sys.argv[3])
    else:
        {"test":test,"calibrate":calibrate,"first":first,"second":second}[op]()
