"""One preparation common to all possible tasks, one response specific to the actual visit and cue."""
from base39 import *
from jobs39 import job,run
import elastic_learn39 as learn
from elastic_learn39 import pred,observer,truth,revise,data,plant,ROOT,R,PILOT,TEST,setup
from elastic_truth39 import FIRST,SECOND,CASES
from elastic_plant39 import MASS,CACHED,PULSE

CHECK=R/"elastic_policy_pilot.json"
METHODS=("active","direct","natural","information","opposite","masked","direct_masked","probability",
         "state","static","nodiff","blind","collapse","assume_early","angle","noreserve","reference")
CHECKS=(*(m for m in METHODS if m not in ("active","direct_masked")),"DID_direct")
assert len(METHODS)==17 and len(CHECKS)==16
LINKED=("active","direct","natural","information","opposite","noreserve")
STATIC=[Path(y.__file__)for y in (learn,pred,observer,truth,revise,data,plant)]
EARLY=np.array([.5,.5,0.,0.,0.])


def source():
    return {**learn.source(),**signed(__file__,*STATIC)}


def utility(v,angle=False):
    return v[...,3 if angle else 1]-.5*(v[...,4]+v[...,6 if angle else 5])


def integrate(v,law,mass=MASS,angle=False,regular=.5):
    assert v.shape[1:]==(7,2,5,17,8)and law.shape==(7,3,12)
    assert np.isclose(mass.sum(),1.)and np.all(mass>=0.)
    # Different future contact events can be indistinguishable at the observation cut.
    obs=law[:,CACHED]
    np.testing.assert_allclose(obs.sum(-1),1.,atol=1.e-12,rtol=0.)
    pay=utility(v,angle)
    estimated=np.einsum("npdwj,w->npdj",pay,mass)
    informed=np.einsum("npdwj,pwb,w->npdbj",pay,obs,mass,optimize=True)
    blocked=v[...,7].mean(-1)
    blocked[:,0]=0. # Suffix zero with prefix zero exactly matches its own reference.
    risk=np.einsum("npdw,w->npd",blocked,mass).mean(2)
    direct_value=estimated.max(-1).mean(2)-regular*risk
    expected=informed.max(-1).sum(-1).mean(2)-regular*risk
    informed_upper=(pay.max(-1)*mass).sum(3).mean(2)-regular*risk
    assert (expected>=direct_value-1.e-10).all()and(expected<=informed_upper+1.e-10).all()
    blind=direct_value.argmax(1)
    best=expected.argmax(1)
    row=np.arange(len(v))
    benefit=expected[row,best]-expected[row,blind]
    active=np.where(benefit>.01,best,blind)
    return dict(active=active,direct=blind,masked=estimated.argmax(-1),risk=risk,
                predicted=expected,without=direct_value,benefit=benefit)


def first_actions(candidates):
    n=len(candidates["arrival"])
    law=observer.likelihood("arrival")
    main=integrate(candidates["arrival"],law)
    other=np.array([0,2,1,4,3,6,5])
    freq=law[:,CACHED]*MASS[:,None]
    info=(freq*np.log(law[:,CACHED]/freq.sum(1,keepdims=True))).sum((1,2))
    full=dict(active=main["active"],direct=main["direct"],natural=np.zeros(n,int),
              information=np.full(n,info.argmax()),opposite=other[main["active"]])
    np.testing.assert_array_equal(PULSE[full["active"]],-PULSE[full["opposite"]])
    for label in ("masked","direct_masked","probability","state"):
        full[label]=full["direct"if label=="direct_masked"else"active"]
    for mode in ("static","nodiff","blind","collapse"):
        full[mode]=integrate(candidates[mode],observer.likelihood(learn.parent(mode)))["active"]
    full["assume_early"]=integrate(candidates["arrival"],law,EARLY)["active"]
    full["angle"]=integrate(candidates["arrival"],law,angle=True)["active"]
    full["noreserve"]=integrate(candidates["arrival"],law,regular=0.)["active"]
    full["reference"]=np.zeros(n,int)
    assert tuple(full)==METHODS
    return dict(prefix=np.stack([full[k]for k in METHODS],1),prior_pay=utility(candidates["arrival"]),
                **{k:v for k,v in main.items()if k not in ("active","direct")})


def infer(v,q,m,nets,post=None,case=None):
    count=len(v["cmd"])
    arrays=[]
    for start in range(0,count,64):
        ix=slice(start,start+64)
        view=learn.slice_group(v,ix)
        forecast=learn.slice_group(q,ix)
        update=learn.slice_group(post,ix)if post is not None else None
        weights=None
        if m=="collapse":
            weights=(update["posterior"][:,:,case]if post is not None
                  else np.broadcast_to(MASS,(len(view["cmd"]),7,5)))
        x=learn.features(view,forecast,m,update,case,weights)
        arrays.append(learn.infer(nets,x))
    return np.concatenate(arrays)


def initial(k):
    v=data.get(k)
    values={}
    for aim in pred.WAYS:
        q=pred.get(k,aim)
        for m in learn.TYPES:
            if learn.parent(m)==aim:
                values[m]=infer(v,q,m,learn.ensemble(m))
                if m=="collapse":
                    np.testing.assert_array_equal(values[m][:,:,:,0],values[m][:,:,:,4])
    return first_actions(values)


def files(k,c=None):
    f=ROOT/"choice"/(k+("_"+c if c else "")+".npz")
    return f,f.with_suffix(".json")


def decision(k):
    setup()
    assert k in TEST
    x=initial(k)
    f,r=files(k)
    save(f,**x)
    write(r,dict(source=source(),tag=k,estimate=sha(learn.LOCK),prior=sha(pred.LOCK),
           channel=sha(observer.CALIBRATED),actions=sha(f)))


def seal1():
    first={}
    rows=[]
    for k in TEST:
        f,r=files(k)
        assert read(r)==dict(source=source(),tag=k,estimate=sha(learn.LOCK),prior=sha(pred.LOCK),
           channel=sha(observer.CALIBRATED),actions=sha(f))
        first[k]=sha(r)
        q=load(f)
        p=q["prefix"]
        assert (q["benefit"]>.01).sum()==(p[:,0]!=p[:,1]).sum()
        rows.append(dict(tag=k,parents=len(p),different=int((p[:,0]!=p[:,1]).sum()),
                 mean_expected=q["benefit"].mean(),**{m:int((p[:,j]!=0).sum())for j,m in enumerate(METHODS)}))
    export(R/"elastic_first_choices.csv",rows)
    write(FIRST,dict(source=source(),groups=first,inputs=sha(data.LOCK),learned=sha(learn.LOCK),
             check=sha(R/"elastic_first_choices.csv")))


def get(k,c=None):
    stamp=read(FIRST if c is None else SECOND)
    f,r=files(k,c)
    assert stamp["groups"][k if c is None else k+"_"+c]==sha(r)and read(r)["actions"]==sha(f)
    return load(f)


def combine(a,posterior,tables):
    n=len(a["prefix"])
    p={m:a["prefix"][:,j]for j,m in enumerate(METHODS)}
    i=np.arange(n)
    answers={}
    def take(m,s):
        # s: parent, preparation, actual visit, cue, option. Per visit choose without any true label.
        assert s.shape==(n,7,3,2,17)
        return s[i,p[m]].argmax(-1).transpose(0,2,1)
    def expect(values,weights):
        return np.einsum("npbdwj,npbw->npbdj",values,weights)
    w=posterior["arrival"]
    raw=utility(tables["arrival"])
    assert raw.shape==(n,7,3,2,5,17)
    common=expect(raw,w)
    for m in LINKED:
        answers[m]=take(m,common)
    for m in ("masked","direct_masked"):
        answers[m]=np.broadcast_to(a["masked"][i,p[m],:,None],(n,2,3))
    answers["probability"]=take("probability",np.einsum("npdwj,npbw->npbdj",a["prior_pay"],w))
    answers["state"]=take("state",expect(raw,np.broadcast_to(MASS,w.shape)))
    for m in ("static","nodiff","blind","collapse"):
        answers[m]=take(m,expect(utility(tables[m]),posterior[learn.parent(m)]))
    w2=w*EARLY
    w2/=w2.sum(-1,keepdims=True)
    answers["assume_early"]=take("assume_early",expect(raw,w2))
    answers["angle"]=take("angle",expect(utility(tables["arrival"],True),w))
    answers["reference"]=np.zeros((n,2,3),int)
    return np.stack([answers[m]for m in METHODS],1)


def reply(k,c,a):
    v=data.get(k)
    mass={}
    values={}
    for aim in pred.WAYS:
        q=pred.get(k,aim)
        post=revise.get(k,c,aim)
        mass[aim]=post["posterior"]
        for m in learn.TYPES:
            if learn.parent(m)!=aim:
                continue
            nets=learn.ensemble(m)
            values[m]=np.stack([infer(v,q,m,nets,post,j)for j in range(3)],2)
        del post
    answers=combine(a,mass,values)
    sensor=truth.prefix(k,c)
    row=np.arange(len(sensor))
    assert answers.shape==(len(sensor),17,2,3)
    for index,m in enumerate(METHODS):
        y=sensor[row,a["prefix"][:,index]]
        for p,q in ((0,1),(0,2),(1,2)):
            eq=(y[:,p]==y[:,q]).all((1,2))
            np.testing.assert_array_equal(answers[eq,index,:,p],answers[eq,index,:,q])
    return answers


def second(k,c):
    setup()
    assert read(revise.HELD)["observation"]==sha(observer.CALIBRATED)
    a=get(k)
    moves=reply(k,c,a)
    f,r=files(k,c)
    save(f,choice=moves)
    write(r,dict(source=source(),tag=k,case=c,first=sha(FIRST),inputs=sha(revise.HELD),actions=sha(f)))


def seal2():
    items={}
    for k,c in truth.FULL:
        f,r=files(k,c)
        assert read(r)==dict(source=source(),tag=k,case=c,first=sha(FIRST),inputs=sha(revise.HELD),actions=sha(f))
        items[k+"_"+c]=sha(r)
    write(SECOND,dict(source=source(),first=sha(FIRST),groups=items,post=sha(revise.HELD),
          measured=sha(truth.HELD)))


def pilot():
    setup()
    rng=np.random.default_rng(396966)
    values=rng.standard_normal((24,7,2,5,17,8))
    values[...,4:]=rng.uniform(0.,1.,values[...,4:].shape)
    values[:,0,:,:,0]=0.
    law=observer.likelihood("arrival")
    v=integrate(values,law)
    swap=integrate(values[:,:,::-1],law)
    np.testing.assert_array_equal(v["active"],swap["active"])
    uniform=integrate(values,np.full_like(law,1./12.))
    np.testing.assert_allclose(uniform["predicted"],uniform["without"],atol=1.e-10)
    estimates=np.zeros((len(values),7))
    pay=utility(values)
    for i in range(7):
        for d0 in range(2):
            for b in range(12):
                p=MASS*law[i,CACHED,b]
                estimates[:,i]+=.5*sum(p[k]*pay[:,i,d0,k]for k in range(5)).max(-1)
    errors=abs(estimates-.5*v["risk"]-v["predicted"])
    assert errors.max()<1.e-10
    first=initial(PILOT)
    answers=reply(PILOT,"nominal",first)
    assert (answers[:,-1]==0).all()and(first["prefix"][:,-1]==0).all()
    write(CHECK,dict(source=source(),trials=24,check=float(errors.max()),roles=len(METHODS),
          orders=list(answers.shape),models=sha(learn.LOCK),noinfo=True,goal=True))
    print(answers.shape,errors.max(),flush=True)


def graph(stage):
    if stage=="first":
        for k in TEST:
            yield job(k,["elastic_policy39.py","decision",k],files(k),pool="gpu",
                     inputs=[CHECK,data.LOCK,learn.LOCK,pred.LOCK,observer.CALIBRATED],sources=STATIC)
        yield job("seal",["elastic_policy39.py","seal1"],[FIRST,R/"elastic_first_choices.csv"],deps=TEST,
                  inputs=[CHECK],sources=STATIC)
    else:
        assert stage=="second"
        names=[]
        for k,c in truth.FULL:
            label=k+"_"+c
            names.append(label)
            yield job(label,["elastic_policy39.py","second",k,c],files(k,c),pool="gpu",
                  inputs=[FIRST,revise.HELD,truth.HELD,learn.LOCK],sources=STATIC)
        yield job("seal",["elastic_policy39.py","seal2"],[SECOND],deps=names,sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        stage=sys.argv[2]
        assert read(CHECK)["source"]==source()
        run("elastic"+stage,graph(stage),dict(cpu=1,gpu=3),reserve=27500,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"decision":decision,"seal1":seal1,"second":second,"seal2":seal2}[op](*sys.argv[2:])
