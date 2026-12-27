"""Finite-set greedy coverage using feedback responses on old development training histories only."""
from base39 import *
from jobs39 import job,run
from itertools import product
import feedback_screen39 as prior
from feedback_screen39 import plant,t,ROOT,R,d,u,limit,actual_cost

SELECT=d.TRAIN[2:6]
REVIEW=d.TRAIN[6:]
LEADS=(-.5,0.,.25,.5,.9,1.3,1.8,2.3)
TRIMS=(-.48,-.30,-.18,-.09,-.04,0.,.06,.12)
G=np.array([[0.,0.,0.],[.12,0.,0.],[-.12,0.,0.],[0.,.008,0.],[.06,.004,.018],
             [.17,.003,.006],[.05,-.002,.016],[-.18,-.006,-.012]])
GRID=list(product(LEADS,TRIMS,range(8)))
CHOICES={"unweighted":0.,"balanced":.5,"robust":2.}
TOTAL=545
CHECK=R/"menu_pilot.json"
PICK=ROOT/"analysis/menu.json"
RESULT=R/"menu_results.json"
STATIC=[Path(q.__file__)for q in (prior,plant,d,u,plant.phase,plant.bank)]


def source():
    return {**prior.source(),**signed(__file__,*STATIC)}


def library(goal,ids):
    # Original 33 keep their stored offsets. Later rows are alternative gain and prefilter combinations.
    indices=np.asarray(ids,dtype=int)
    assert indices.ndim==1 and (indices>=0).all()and(indices<TOTAL).all()
    prior,gains=plant.menu(goal)
    result=np.empty((len(goal),2,len(indices),20))
    settings=np.empty((len(indices),3))
    tick=np.arange(20)
    by_lead={}
    for j,i in enumerate(indices):
        if i<33:
            result[:,:,j]=prior[:,:,i]
            settings[j]=gains[i]
            continue
        lead,trim,g=GRID[i-33]
        if lead not in by_lead:
            t0=np.clip(tick+lead,0.,19.)
            k=t0.astype(int)
            by_lead[lead]=(1.-t0+k)*goal[:,:,k]+(t0-k)*goal[:,:,(k+1).clip(max=19)]
        delta=by_lead[lead]-goal+trim*goal
        delta[:,:,0]=0.
        result[:,:,j]=delta.clip(-.012,.012)
        settings[j]=G[g]
    assert not result[...,0].any()and abs(result).max()<=.01200001
    return result,settings


def paths(k):
    f=ROOT/"analysis"/("pool_"+k+".npz")
    return f,f.with_suffix(".json")


def evaluate(k):
    assert k in (*SELECT,*REVIEW)
    if k in REVIEW:
        assert read(PICK)["source"]==source()
    t.set_num_threads(1)
    v,h=prior.inputs(k)
    n=len(v["cmd"])
    args=plant.prepare(k,v,h,"original")
    gain=np.empty((n,7,2,2,TOTAL))
    feasible=np.empty_like(gain,dtype=bool)
    sensor=args["sensor"]
    equal=(sensor[:,:,0]==sensor[:,:,1]).all((-1,-2))
    for first in range(0,n,16):
        ix=slice(first,min(first+16,n))
        part=lambda x:{r:q[ix]for r,q in x.items()}
        goal=v["options"][ix]
        y,_=plant.run(d.KINDS[k],part(h),part(args),goal,*library(goal,np.arange(TOTAL)))
        _,_,g,bad,_,_=actual_cost(y)
        gain[ix]=g
        feasible[ix]=~bad
        if first%128==0:
            print(k,first,flush=True)
    same=prior.before.charges(k,"lead","early",True)
    _,_,expected,bad,_,_=actual_cost(same)
    np.testing.assert_allclose(expected,gain[...,:17],atol=1.e-9,rtol=0.)
    np.testing.assert_array_equal(~bad,feasible[...,:17])
    f,r=paths(k)
    save(f,gain=gain,ok=feasible,equal=equal)
    write(r,dict(source=source(),tag=k,items=gain.size,file=sha(f),prior=sha(prior.FINAL),
              locked=sha(PICK)if k in REVIEW else "training"))


def pool(keys):
    results=[]
    for k in keys:
        a,r=paths(k)
        obj=read(r)
        assert obj["source"]==source()and obj["file"]==sha(a)and obj["tag"]==k
        if k in REVIEW:
            assert obj["locked"]==sha(PICK)
        results.append(load(a))
    return {k:np.concatenate([q[k]for q in results])for k in results[0]}


def utility(gain,ok):
    return np.where(ok,gain,0.)-.5*(~ok)-.5*(gain< -1.e-7)


def objective(benefit,ok,idx,eta):
    m=benefit[...,idx]
    a=ok[...,idx]
    return (.5*m.max(-1).mean()+.5*m.mean(-2).max(-1).mean()+
            .5*eta*(a.any(-1).mean()+a.all(-2).any(-1).mean()))


def greedy(benefit,ok,eta,count=16,device="cuda"):
    t.set_num_threads(1)
    val=t.as_tensor(benefit.reshape(-1,2,benefit.shape[-1]),device=device,dtype=t.float64)
    success=t.as_tensor(ok.reshape(-1,2,ok.shape[-1]),device=device,dtype=t.bool)
    assert val.shape==success.shape
    idx=[0]
    average=val.mean(1)
    joint=success.all(1)
    current,shared=val[:,:,0],average[:,0]
    a,b=success[:,:,0],joint[:,0]
    def total():
        return float(.5*(current.mean()+shared.mean())+.5*eta*(a.double().mean()+b.double().mean()))
    old=total()
    initial=old
    steps=[]
    for j in range(count):
        gain=(val-current[...,None]).clamp_min_(0).mean((0,1))
        gain+=(average-shared[...,None]).clamp_min_(0).mean(0)
        if eta:
            gain+=eta*((success&~a[...,None]).double().mean((0,1))+(joint&~b[...,None]).double().mean(0))
        gain*=.5
        x=gain.cpu().numpy()
        assert abs(x[idx]).max()<1.e-10
        x[idx]=-np.inf
        chosen=int(x.argmax())
        current=t.maximum(current,val[:,:,chosen])
        shared=t.maximum(shared,average[:,chosen])
        a=a|success[:,:,chosen]
        b=b|joint[:,chosen]
        idx.append(chosen)
        now=total()
        gap=float(x[chosen])
        assert abs(now-old-gap)<1.e-9
        assert gap>=-1.e-11 and (not steps or gap<=steps[-1]["marginal"]+1.e-9)
        steps.append(dict(step=j+1,slot=chosen,marginal=gap,objective=now,improvement=now-initial))
        old=now
    assert abs(objective(benefit,ok,idx,eta)-old)<1.e-10
    return idx,steps


def pilot():
    rng=np.random.default_rng(396603)
    y=rng.normal(size=(32,3,2,2,20))
    ok=rng.uniform(size=y.shape)>.4
    y[...,-1]=y[...,1]
    ok[...,-1]=ok[...,1]
    for eta in CHOICES.values():
        a,z=greedy(y,ok,eta,count=8)
        assert a==greedy(y,ok,eta,count=8,device="cpu")[0]
        for j in range(1,len(a)):
            value=objective(y,ok,a[:j],eta)
            deltas=[-np.inf if f in a[:j]else objective(y,ok,[*a[:j],f],eta)-value for f in range(20)]
            assert a[j]==int(np.argmax(deltas))and abs(max(deltas)-z[j-1]["marginal"])<1.e-10
    k=d.PILOT
    v,h=prior.inputs(k,2)
    before=plant.prepare(k,v,h,"original")
    schedules=library(v["options"],list(range(TOTAL)))
    target=(d.KINDS[k],h,before,v["options"],*schedules)
    prices,outputs=plant.run(*target,detail=True)
    actual=[]
    for i in range(0,TOTAL,55):
        part=[schedules[0][:,:,i:i+55],schedules[1][i:i+55]]
        q,seq=plant.replay(*target[:4],*part)
        np.testing.assert_array_equal(seq[...,:4],outputs[:,:,:,:,i:i+55,:,:4])
        actual.append(q)
    err=float(abs(prices-np.concatenate(actual,axis=4)).max())
    assert err<1.e-9
    write(CHECK,dict(source=source(),checked=prices.shape,price_gap=err,greedy_checks=24,devices=2))
    print("pilot",prices.shape,err,flush=True)


def select():
    q=pool(SELECT)
    benefit=utility(q["gain"],q["ok"])
    chosen={}
    trace=[]
    for mode,eta in CHOICES.items():
        idx,log=greedy(benefit,q["ok"],eta)
        chosen[mode]=idx
        for item in log:
            slot=item["slot"]
            if slot>=33:
                lead,trim,g=GRID[slot-33]
                a,b,c=G[g]
            else:
                lead=trim=a=b=c=""
            trace.append(dict(name=mode,eta=eta,**item,advance=lead,scale_delta=trim,gp=a,gd=b,gi=c))
        print(mode,idx,log[-1],flush=True)
    export(R/"menu_trajectory.csv",trace)
    write(PICK,dict(source=source(),train={k:sha(paths(k)[1])for k in SELECT},
         chosen=chosen,primary="balanced",trace=sha(R/"menu_trajectory.csv")))


def report():
    assert read(PICK)["source"]==source()
    rows=[]
    levels=[]
    for name,keys in (("select",SELECT),("review",REVIEW)):
        group=pool(keys)
        menus=dict(**plant.MENUS,**read(PICK)["chosen"],all=list(range(TOTAL)))
        for m,idx in menus.items():
            g=group["gain"][...,idx]
            ok=group["ok"][...,idx]
            benefit=utility(g,ok)
            qualified=np.where(ok,g,0.)
            impossible=~ok.any(-1)
            shared=ok.all(-2).any(-1)
            obj={label:objective(benefit,ok,list(range(len(idx))),eta)for label,eta in CHOICES.items()}
            for metric,y in (("Q",qualified),("U",benefit),("G",g)):
                info,cap=limit(y,group["equal"])
                rows.append(dict(group=name,method=m,query=len(idx),metric=metric,parents=len(y),
                          **{k:q.mean()for k,q in info.items()},**obj))
            for j in range(7):
                levels.append(dict(group=name,method=m,query=len(idx),slot=j,parents=len(g),
                      amplitude=plant.ACTIONS[j],blocked=impossible[:,j].any(2).mean(),
                      shared=shared[:,j].mean(),admissible=ok[:,j].sum(-1).mean(),
                      max_gain=qualified[:,j].max(-1).mean(),common_gain=qualified[:,j].mean(2).max(-1).mean()))
    export(R/"menu_results.csv",rows)
    export(R/"menu_slots.csv",levels)
    write(RESULT,dict(source=source(),selection=sha(PICK),pool=TOTAL,select=2048,review=1024,
           trajectories=3072*7*2*2*TOTAL,files={k:sha(paths(k)[1])for k in (*SELECT,*REVIEW)}))


def graph():
    for k in SELECT:
        yield job(k,["menu_select39.py","evaluate",k],paths(k),pool="gpu",inputs=[CHECK,prior.FINAL,
             prior.before.files(k,"lead","early","truth")[1]],sources=STATIC)
    yield job("pick",["menu_select39.py","select"],[PICK,R/"menu_trajectory.csv"],deps=SELECT,
           inputs=[CHECK],pool="gpu",sources=STATIC)
    for k in REVIEW:
        yield job(k,["menu_select39.py","evaluate",k],paths(k),deps=["pick"],pool="gpu",
                inputs=[CHECK,prior.FINAL,prior.before.files(k,"lead","early","truth")[1]],sources=STATIC)
    yield job("summary",["menu_select39.py","report"],[RESULT,R/"menu_results.csv",R/"menu_slots.csv"],
            deps=REVIEW,inputs=[CHECK],sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("feedbackmenu",graph(),dict(cpu=1,gpu=2),reserve=28500,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"evaluate":evaluate,"select":select,"report":report}[cmd](*sys.argv[2:])
