"""Change only future telemetry noise. The controller has no access to any other realization."""
from base39 import *
import loop39 as closed
from loop39 import fc,sim,replay,audit,profile,CLOCK
from sample39 import PILOT,LOOP,KINDS,SPEC,data,u
from base37 import SIGMA
import torch as t

BASE=OUT/"coupling"
for part in ("raw","score","report","pilot"):
    (BASE/part).mkdir(exist_ok=True,parents=True)
REPS=8
POLICY={"dev":(None,None),"main":("joint","strict15"),"native":("joint","native"),
        "selected":("joint","selected"),"neural":("neural","strict15"),
        "single":("single","strict15"),"direct":("direct","strict15"),
        "M_average":("M_average","native"),"U_drive":("U_drive","native")}
assert len(POLICY)==9


def origin():
    return {**closed.source(),**signed(__file__,SRC/"control_score39.py")}


def paths(tag,name):
    f=BASE/("pilot" if tag==PILOT else "raw")/(tag+"_"+name+".npz")
    return [f,f.with_suffix(".json")]


def repeat_noise(tag,k):
    assert 0<k<REPS
    original,n=SPEC[tag][:2]
    rng=np.random.default_rng([391101,original,k])
    return np.repeat(rng.normal(size=(n,20,3))*SIGMA,2,axis=0)


def scenarios(tag,v0,h0):
    first=h0["noise"][0,:,:20]
    np.testing.assert_array_equal(first[::2],first[1::2])
    for i,kind in enumerate(KINDS):
        v,h=profile(v0,i),profile(h0,i)
        np.testing.assert_array_equal(first,h["noise"][:,:20])
        for k in range(REPS):
            noise=first if k==0 else repeat_noise(tag,k)
            yield i,k,kind,v,dict(h,noise=noise)


def exposure(trace,obs0,h,v):
    # Instantaneous deviation from the unmodified lower-level law on the same history.
    n=len(trace)
    y=u.basic.ref.receive(trace[:,:,1:4],h["noise"])
    seen=np.concatenate((obs0[:,None],y[:,:-1]),axis=1)
    prev=np.concatenate((v["cmd"][:,-1,None],trace[:,:-1,0]),axis=1)
    base,_=closed.laws.reference_action(closed.laws.CONTINUE,seen,v["ref"][:,:20].astype("d"),0.,prev)
    return abs(trace[...,0]-base)


def solve(tag,name,kind,nets,rule,v,h,original=None,check=False):
    m,_=POLICY[name]
    ref=v["ref"][:,:20].astype("d")
    n=len(ref)
    if name=="dev":
        trace,cost=replay.baseline(kind,v,h)
        assert (exposure(trace,v["packet"][:,-1],h,v)==0.).all()
        return dict(command=trace[...,0],cost=cost)
    if tag==PILOT:
        a=closed.execute(m,nets[6101],rule,None,kind,v,h,pilot=check)
    elif original is None:
        a=closed.trials(m,nets,rule,None,tag,kind,v,h)
    else:
        a=original
    # No need to reconstruct any uncommitted continuation to score final commands.
    # Every revision preserves its own already-issued prefix, checked here and in closed.execute.
    plans=a["plans"]
    assert plans.shape==(n,4,20)
    assert (plans[:,0,0]==0.).all()
    for j,tick in enumerate(CLOCK[1:],start=1):
        np.testing.assert_array_equal(plans[:,j,:tick+1],plans[:,j-1,:tick+1])
    trace=replay.replay(kind,v,h,plans[:,-1:])[:,0]
    if original is not None:
        np.testing.assert_array_equal(trace[...,0],original["command"])
    else:
        np.testing.assert_array_equal(trace,a["trace"])
    cost=audit.recompute(trace,h["past"],ref)
    independent=sim.costs(trace[:,None],ref,h["past"])[:,0]
    np.testing.assert_allclose(independent,cost,rtol=0.,atol=1.e-9)
    if original is not None:
        old=original["base"]+original["change"][:,-1]*np.array([-1.]+[1.]*12)
        np.testing.assert_allclose(old,cost,rtol=0.,atol=1.e-9)
    diff=exposure(trace,v["packet"][:,-1],h,v)
    return dict(command=trace[...,0],cost=independent,first=plans[:,0],
         proposal=a["choice"],applied=plans[:,-1],local=diff.max(1),excited=(diff>sim.EPS).any(1))


def gather(rows):
    return {k:np.stack([x[k]for x in rows]).reshape(4,REPS,*rows[0][k].shape)for k in rows[0]}


def verify(result,base,name,original=None):
    assert result["cost"].shape[:2]==(4,REPS)
    np.testing.assert_array_equal(result["command"][...,:1],base["command"][...,:1])
    trigger=(abs(result["command"]-base["command"])>sim.EPS).any(-1)
    if name=="dev":
        assert not trigger.any()
        return dict(activated=0,local_mismatch=0,parents=len(trigger[0,0])//2)
    same=np.broadcast_to(result["first"][:,:1],result["first"].shape)
    np.testing.assert_array_equal(result["first"],same)
    if original is not None:
        np.testing.assert_array_equal(trigger[:,0],original["active"][:,:,-1])
    for j in range(4):
        np.testing.assert_array_equal(result["proposal"][j,:, :,0],
                np.broadcast_to(result["proposal"][j,:1,:,0],trigger[j].shape))
    # Tiny biases can be amplified later. Preserve both activation definitions as diagnostics.
    return dict(activated=int(trigger.sum()),local_mismatch=int((trigger!=result["excited"]).sum()),
         parents=len(trigger[0,0])//2)


def signature(tag,name):
    return dict(data=sha(closed.data.files(tag)[2]),source=origin(),key=name,tag=tag,
                reps=REPS,selection=sha(closed.C/"selected.json")if tag!=PILOT else None)


def get(tag,name):
    f,r=paths(tag,name)
    info=read(r)
    assert info["metadata"]==signature(tag,name)
    if "alias"in info:
        assert info["alias"]=="main" and name=="selected"
        assert info["record"]==sha(paths(tag,"main")[1])
        return get(tag,"main")
    assert sha(f)==info["data"]
    return load(f)


def run(tag,name):
    assert tag in LOOP
    v0,h0=data(tag),data(tag,True)
    f,r=paths(tag,name)
    m,key=POLICY[name]
    before=signature(tag,name)
    if key=="selected"and closed.codes("control",key)=="strict15":
        q=get(tag,"main")
        original=closed.get("control",m,key,tag)
        np.testing.assert_array_equal(q["command"][:,0],original["command"])
        write(r,dict(metadata=before,alias="main",record=sha(paths(tag,"main")[1])))
        print(tag,name,"same rule",flush=True)
        return
    nets={}
    rule=None
    original=None
    if name!="dev":
        fc.setup()
        rule=closed.codes("control",key)
        weights={str(s):fc.fingerprint(m,s)for s in fc.seeds(m)}
        meta=read(closed.targets("control",m,key,tag)[1])
        assert meta["weights"]==weights and meta["use"]==rule
        nets={s:fc.network(m,s)for s in fc.seeds(m)}
        original=closed.get("control",m,key,tag)
    rows=[]
    for i,k,kind,v,h in scenarios(tag,v0,h0):
        first=profile(original,i)if k==0 and original is not None else None
        part=solve(tag,name,kind,nets,rule,v,h,first)
        rows.append(part)
        if k==0:
            print(tag,name,kind,flush=True)
    result=gather(rows)
    base=result if name=="dev"else get(tag,"dev")
    stats=verify(result,base,name,original)
    if original is not None:
        np.testing.assert_allclose(original["base"],base["cost"][:,0],rtol=0.,atol=1.e-9)
    assert before==signature(tag,name)
    save(f,**result)
    write(r,dict(metadata=before,data=sha(f),stats=stats))
    print(tag,name,stats,flush=True)


@t.inference_mode()
def pilot():
    fc.setup()
    tag=PILOT
    v,h=data(tag),data(tag,True)
    # Keep a small number of full pairs, the original seed assignment does not enter this test.
    take=12
    parts=list(scenarios(tag,v,h))
    results={}
    for name in POLICY:
        m,k=POLICY[name]
        if name=="selected":
            continue
        nets={}if name=="dev"else {6101:fc.network(m,6101,pilot=True)}
        rows=[]
        for i,j,kind,a,b in parts:
            use=lambda d:fc.subset(d,slice(0,take))
            rows.append(solve(tag,name,kind,nets,k,use(a),use(b),check=j==0))
        x=gather(rows)
        save(paths(tag,name)[0],**x)
        stats=verify(x,x if name=="dev"else load(paths(tag,"dev")[0]),name)
        results[name]=stats
        print(name,stats,flush=True)
    write(BASE/"report/coupling_pilot.json",dict(results=results,source=origin(),replicates=REPS,programs=4))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        run(sys.argv[1],sys.argv[2])
