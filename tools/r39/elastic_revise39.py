"""Condition on one prefix packet sequence, update continuous state once, and propagate all five futures."""
from base39 import *
from jobs39 import job,run
import elastic_observe39 as observer
from elastic_observe39 import pred,truth,setup,t,data,plant,WAYS,d,ROOT,R,PILOT
from elastic_prior39 import tensor,LEARN,TEST,u,motor
from elastic_truth39 import CASES

WORK=ROOT/"revised"
WORK.mkdir(exist_ok=True)
LEARNED=WORK/"learning.json"
HELD=WORK/"checked.json"
CHECK=R/"elastic_revise_pilot.json"
STATIC=[Path(q.__file__)for q in (observer,pred,truth,data,plant,motor)]
GROUPS=dict(learning=[(k,"nominal")for k in LEARN],checked=truth.FULL)
STAMPS=dict(learning=LEARNED,checked=HELD)


def source():
    return {**observer.source(),**signed(__file__,*STATIC)}


def files(k,c,m):
    f=WORK/f"{k}_{c}_{m}.npz"
    return f,f.with_suffix(".json")


def sealpath(k):
    if k==PILOT:
        return truth.PROBE
    return truth.FIT if k in LEARN else truth.HELD


def one(actor,q,v,measurement,correction,i,p,b,m,do_test=False):
    n=len(i)
    observed=tensor(measurement[i,p,b])
    # Reconstruct recurrent memory from the original initial belief. Do not append the same history twice.
    pulses=tensor(plant.PULSE[p])[:,None]
    replay=pred.prepare(actor,tensor(q["start"][i]),tensor(q["memo"][i]),tensor(v["cmd"][i,-1]),
              tensor(v["packet"][i,-1]),pulses,m,actual=observed[:,None])
    z=tensor(q["state"][i,p]).clone()
    # The state head was trained to correct the preview, not the already corrected state.
    z[...,:8]+=tensor(correction[i,p,b])
    z[...,6:8]=z[...,6:8].clamp(-1.,1.)
    h=replay["memory"][:,0]
    y=replay["seen"][:,0]
    tape=replay["head"][:,0]
    assert t.equal(y,observed[:,None,-1].expand(n,3,3))
    later=pred.attach(z,h,y,tape)
    assert t.equal(later[0][:,2,:8],later[0][:,4,:8])
    assert t.equal(later[1][:,2],later[1][:,4])
    goal=v["options"][i]
    offsets=tensor(plant.schedule(goal,"large"))
    result=pred.forecast(actor,*later,tensor(goal),offsets,m)
    if do_test:
        a=pred.forecast(actor,*later,tensor(goal[:,::-1].copy()),offsets.flip(1),m)
        for k in result:
            assert t.equal(result[k],a[k].flip(1))
    return dict(state=z[...,:8],**result)


@t.inference_mode()
def revise(k,c,m,pilot=False):
    setup()
    barrier=sealpath(k)
    assert k in (*LEARN,*TEST,PILOT)
    if k in TEST:
        assert read(truth.FIRST)["inputs"]==sha(data.LOCK) and k in read(truth.FIRST)["groups"]
        assert read(truth.HELD)["items"][truth.files(k,c,"prefix")[1].name]==sha(truth.files(k,c,"prefix")[1])
    q=pred.get(k,m)
    v=data.get(k)
    sensor=truth.prefix(k,c)
    x=observer.design(v,q,sensor)
    group=observer.ensemble(m)
    prob,correction=observer.infer(group,x)
    posterior=observer.posterior(prob,observer.likelihood(m))
    n=len(sensor)
    assert sensor.shape==(n,7,3,8,3)and posterior.shape==(n,7,3,5)
    issued={}
    ids=u.assign(k)[::2]
    for seed in SEEDS:
        actor=motor.fetch("arrival",seed)
        use=np.flatnonzero(ids==seed)
        owner,prefix,visit=np.indices((len(use),7,3)).reshape(3,-1)
        owner=use[owner]
        for l in range(0,len(owner),128):
            ix=slice(l,min(l+128,len(owner)))
            i,p,b=owner[ix],prefix[ix],visit[ix]
            batch=one(actor,q,v,sensor,correction,i,p,b,m,pilot and not l)
            if pilot and l==0:
                different=sensor.copy()
                different[i[0],p[0],1:]+=1.5
                prob1,delta1=observer.infer(group,observer.design(v,q,different))
                # Compare the first visit only. Changing a sibling cannot change any of its physical effects.
                assert b[0]==0
                np.testing.assert_array_equal(prob[i[0],p[0],0],prob1[i[0],p[0],0])
                other=one(actor,q,v,different,delta1,i,p,b,m)
                for name,a in batch.items():
                    assert t.equal(a[0],other[name][0]),name
            for name,z in batch.items():
                if name=="motion"and k in LEARN:
                    continue
                a=z.cpu().numpy()
                if name not in issued:
                    issued[name]=np.empty((n,7,3,*a.shape[1:]),a.dtype)
                issued[name][i,p,b]=a
        print(k,c,m,seed,len(use),flush=True)
    same_counts=[]
    for a,b in ((0,1),(0,2),(1,2)):
        equal=(sensor[:,:,a]==sensor[:,:,b]).all((2,3))
        same_counts.append(int(equal.sum()))
        np.testing.assert_array_equal(posterior[:,:,a][equal],posterior[:,:,b][equal])
        for name,x0 in issued.items():
            left,right=x0[:,:,a][equal],x0[:,:,b][equal]
            if len(left):
                # Small changes of GEMM shape in a tail tile must not distinguish two equal visits.
                np.testing.assert_allclose(left,right,atol=3.e-4,rtol=2.e-5)
                x0[:,:,b][equal]=left
    f,r=files(k,c,m)
    save(f,posterior=posterior,prob=prob,**issued)
    write(r,dict(source=source(),group=k,case=c,mode=m,observed=sha(truth.files(k,c,"prefix")[1]),same=same_counts,
          prior=sha(pred.files(k,m)[1]),update=sha(observer.CALIBRATED),allowed=sha(barrier),result=sha(f)))


def get(k,c,m):
    a,r=files(k,c,m)
    if k!=PILOT:
        assert read(LEARNED if k in LEARN else HELD)["items"][r.name]==sha(r)
    obj=read(r)
    assert obj["result"]==sha(a)and obj["source"]==source()
    return load(a)


def pilot():
    records=[]
    for m in WAYS:
        revise(PILOT,"nominal",m,True)
        q=get(PILOT,"nominal",m)
        assert q["state"].shape==(64,7,3,3,8)
        assert q["price"].shape==(64,7,3,2,5,17,11)
        records.append(dict(mode=m,observations=64*21,rollouts=64*21*170,
             receipt=sha(files(PILOT,"nominal",m)[1])))
    write(CHECK,dict(source=source(),records=records,repeat=True,permutation=True))


def seal(stage):
    items={}
    for k,c in GROUPS[stage]:
        for m in WAYS:
            a,r=files(k,c,m)
            q=read(r)
            assert q["source"]==source()and q["result"]==sha(a)and q["observed"]==sha(truth.files(k,c,"prefix")[1])
            assert q["allowed"]==sha(sealpath(k))and q["prior"]==sha(pred.files(k,m)[1])
            items[r.name]=sha(r)
    write(STAMPS[stage],dict(source=source(),items=items,observation=sha(observer.CALIBRATED)))


def graph(stage):
    keys=[]
    for k,c in GROUPS[stage]:
        for m in WAYS:
            j="_".join((k,c,m))
            keys.append(j)
            yield job(j,["elastic_revise39.py","revise",k,c,m],files(k,c,m),pool="gpu",
                     inputs=[CHECK,sealpath(k),observer.CALIBRATED,pred.LOCK,truth.files(k,c,"prefix")[1]],
                     sources=STATIC)
    yield job("seal",["elastic_revise39.py","seal",stage],[STAMPS[stage]],deps=keys,sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        stage=sys.argv[2]
        assert read(CHECK)["source"]==source()and stage in STAMPS
        run("elasticupdate"+stage,graph(stage),dict(cpu=1,gpu=4),reserve=29000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"revise":revise,"seal":seal}[op](*sys.argv[2:])
