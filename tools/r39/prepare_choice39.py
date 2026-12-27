"""Two-stage control with a shared, empirically calibrated observation law."""
from base39 import *
import prepare_learn39 as train
from prepare_learn39 import pred,d,sim,MODELS,TRAIN,CAL,TEST,PILOT,ROOT,R
from prepare_data39 import ACTIONS,AMPLITUDE,BEFORE,AFTER,CONDITIONS
from jobs39 import job,run

BINS=np.array([.05,.20,.35,.50,.65,.80,.95])
FIRST=("active","direct","natural","information","opposite")
HANDS=(*FIRST,*MODELS[1:])
LIMIT=.01
PRIOR=ROOT/"plans/channel.json"
MATH=R/"prepare_choice_test.json"
STATIC=[Path(q.__file__)for q in (train,pred,d,sim)]


def source():
    return {**train.source(),**signed(__file__,*STATIC)}


def bins(prob):
    return np.searchsorted(BINS,prob,side="right")


def channel(scores):
    assert scores.shape[1:]==(7,2)
    observed=bins(scores)
    hist=(observed[...,None]==np.arange(8)).sum(0)
    assert (hist.sum(-1)==len(scores)).all()
    law=(hist+.5)/(len(scores)+4.)
    np.testing.assert_allclose(law.sum(-1),1.)
    return hist,law


def information(law):
    # Both the task sign and load class have a uniform prior.
    marginal=.5*law.sum(1,keepdims=True)
    return .5*(law*(np.log(law)-np.log(marginal))).sum((1,2))


def value_matrix(utility,law):
    # utility: parent, prefix, future direction, load, suffix.
    # directions are known at second-stage inference; no chosen sign enters first-stage selection.
    assert utility.shape[1:]==(7,2,2,17) and law.shape==(7,2,8)
    np.testing.assert_allclose(law.sum(2),1.,atol=1.e-12)
    blind=utility.mean(3)
    integrated=np.einsum("npdwj,pwb->npdbj",utility,law)
    base=blind.max(-1).mean(2)
    informed=.25*integrated.max(-1).sum((2,3))
    full=utility.max(-1).mean((2,3))
    assert (base<=informed+1.e-10).all()and (informed<=full+1.e-10).all()
    n=len(utility)
    i=np.arange(n)
    choose0=base.argmax(1)
    best=informed.argmax(1)
    benefit=informed[i,best]-informed[i,choose0]
    selected=np.where(benefit>LIMIT,best,choose0)
    other=np.array([0,2,1,4,3,6,5])[selected]
    np.testing.assert_array_equal(AMPLITUDE[other],-AMPLITUDE[selected])
    info=np.full(n,information(law).argmax())
    route=np.stack((selected,choose0,np.zeros(n,int),info,other),1)
    return dict(choice=route,masked=blind.argmax(-1),answer=integrated.argmax(-1),
             direct=base,informed=informed,full=full,benefit=benefit)


def estimate_response(v,q,sensor,model):
    return train.estimate(model,train.evidence(v,q,sensor),"signal")[...,0]


def models(kind,m):
    return [train.readout(kind,m,s)for s in SEEDS]


def calibrate():
    train.setup()
    results={}
    totals=[]
    for m in pred.VARIANTS:
        classifier=models("signal",m)
        rows=[]
        for k in CAL:
            z=estimate_response(d.get(k),pred.get(k,m),sim.prefix(k,"early"),classifier)
            rows.append(z)
        h,law=channel(np.concatenate(rows))
        assert (h.sum(-1)==2048).all()
        results[m]=dict(law=law.tolist(),counts=h.tolist())
        for p in range(7):
            totals.append(dict(model=m,prefix=p,amplitude=AMPLITUDE[p],n=2048,
                information_nats=information(law)[p],prior_error=.5*np.minimum(law[p,0],law[p,1]).sum(),
                bins_using_heavy=int((law[p,1]>law[p,0]).sum())))
    export(R/"prepare_channels.csv",totals)
    write(PRIOR,dict(source=source(),calibration=results,training=sha(train.LOCK),bins=BINS.tolist(),
                     table=sha(R/"prepare_channels.csv"),subjects=2048))
    print(len(totals),flush=True)


def calibrated(m):
    info=read(PRIOR)
    assert info["source"]==source()and info["training"]==sha(train.LOCK)
    return np.asarray(info["calibration"][train.parent(m)]["law"])


def paths(k,phase,case=None):
    f=ROOT/"plans"/((k+("_"+case if case is not None else "")+"_"+phase)+".npz")
    return f,f.with_suffix(".json")


def estimate(k,v,m,ensemble,law):
    output=pred.get(k,train.parent(m))
    x=train.value(v,output,m)
    values=train.estimate(ensemble,x,"value")
    assert values.shape==(len(x),7,2,2,17,4)
    np.testing.assert_array_equal(values[...,0,:],values[...,1,:])
    values[:,0,:,:,:2]=0.
    u=values[...,1]-.5*(values[...,2]+values[...,3])
    y=value_matrix(u,law)
    assert not (y["masked"]==1).any() and not (y["answer"]==1).any()
    return y


def decision(k):
    train.setup()
    v=d.get(k)
    out={}
    for m in MODELS:
        values=estimate(k,v,m,models("value",m),calibrated(m))
        out.update({m+"_"+x:q for x,q in values.items()})
    f,r=paths(k,"before")
    save(f,**out)
    write(r,dict(source=source(),channel=sha(PRIOR),group=k,price=sha(train.LOCK),
            prediction=sha(pred.LOCK),actions=sha(f)))
    print(k,int((out["arrival_choice"][:,0]!=out["arrival_choice"][:,1]).sum()),flush=True)


def first():
    registry={}
    for k in TEST:
        f,r=paths(k,"before")
        assert read(r)==dict(source=source(),channel=sha(PRIOR),group=k,price=sha(train.LOCK),
            prediction=sha(pred.LOCK),actions=sha(f))
        registry[k]=sha(r)
    write(BEFORE,dict(source=source(),groups=registry,channel=sha(PRIOR),prediction=sha(pred.LOCK)))


def before(k):
    f,r=paths(k,"before")
    assert read(BEFORE)["groups"][k]==sha(r)and read(r)["actions"]==sha(f)
    a=load(f)
    return {name:{key[len(name)+1:]:v for key,v in a.items()if key.startswith(name+"_")}for name in MODELS}


def response(score,law,plan):
    # Each prefix's posterior is an independent lookup based on its own received evidence.
    b=bins(score)
    h=np.arange(b.shape[1])[None,:,None]
    heavy=law[h,1,b]/(law[h,0,b]+law[h,1,b])
    selection=np.take_along_axis(plan["answer"],np.broadcast_to(b[:,:,None],(*b.shape[:2],2,2)),axis=3)
    return dict(mass=heavy,selected=selection,score=score)


def answer(k):
    train.setup()
    v=d.get(k)
    decisions=before(k)
    bags={m:{}for m in CONDITIONS}
    for m in pred.VARIANTS:
        predictor=models("signal",m)
        q=pred.get(k,m)
        law=calibrated(m)
        for case in CONDITIONS:
            sensor=sim.prefix(k,case)
            scores=estimate_response(v,q,sensor,predictor)
            identical=(sensor[:,:,0]==sensor[:,:,1]).all((2,3))
            np.testing.assert_array_equal(scores[:,:,0][identical],scores[:,:,1][identical])
            for candidate in (a for a in MODELS if train.parent(a)==m):
                moves=response(scores,law,decisions[candidate])
                j=moves["selected"].transpose(0,1,3,2)
                np.testing.assert_array_equal(j[:,:,0][identical],j[:,:,1][identical])
                bags[case].update({candidate+"_"+x:y for x,y in moves.items()})
            if case in ("late","none"):
                assert identical.all()
    for case in CONDITIONS:
        f,r=paths(k,"after",case)
        save(f,**bags[case])
        write(r,dict(source=source(),group=k,case=case,first=sha(BEFORE),
                 sensor=sha(sim.paths(k,case,"prefix")[1]),actions=sha(f)))
    print(k,len(bags),flush=True)


def second():
    registry={}
    for k,case in sim.ACTIVE:
        f,r=paths(k,"after",case)
        assert read(r)==dict(source=source(),group=k,case=case,first=sha(BEFORE),
                 sensor=sha(sim.paths(k,case,"prefix")[1]),actions=sha(f))
        registry[k+"_"+case]=sha(r)
    write(AFTER,dict(source=source(),groups=registry,first=sha(BEFORE),received=sha(sim.RECEIVED)))


def after(k,case):
    f,r=paths(k,"after",case)
    assert read(AFTER)["groups"][k+"_"+case]==sha(r)and read(r)["actions"]==sha(f)
    a=load(f)
    return {m:{key[len(m)+1:]:v for key,v in a.items()if key.startswith(m+"_")}for m in MODELS}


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
    write(MATH,dict(source=source(),parents=64,posterior_choices=64*7*2*2,
          error=float(abs(expected-x["informed"]).max()),hidden_sign=True))
    print("posterior decisions",64*7*2*2,flush=True)


def graph(stage):
    if stage=="first":
        yield job("calibrate",["prepare_choice39.py","calibrate"],[PRIOR,R/"prepare_channels.csv"],
              sources=STATIC,inputs=[train.LOCK,sim.TRAINED],pool="gpu")
        for k in TEST:
            yield job(k,["prepare_choice39.py","decision",k],paths(k,"before"),deps=["calibrate"],
                 inputs=[train.LOCK,pred.LOCK,MATH],pool="gpu",sources=STATIC)
        yield job("first",["prepare_choice39.py","first"],[BEFORE],deps=TEST,sources=STATIC)
    else:
        for k in TEST:
            yield job(k,["prepare_choice39.py","respond",k],
                   [p for m in CONDITIONS for p in paths(k,"after",m)],
                   inputs=[BEFORE,sim.RECEIVED],sources=STATIC,pool="gpu")
        yield job("second",["prepare_choice39.py","second"],[AFTER],deps=TEST,sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        stage=sys.argv[2]
        assert stage in ("first","second")and read(MATH)["source"]==source()
        run("prepare"+stage,graph(stage),dict(cpu=2,gpu=3),reserve=20300,check="--check"in sys.argv)
    elif op=="decision":
        decision(sys.argv[2])
    elif op=="respond":
        answer(sys.argv[2])
    else:
        {"test":test,"calibrate":calibrate,"first":first,"second":second}[op]()
