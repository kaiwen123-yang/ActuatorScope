"""Causal independent execution followed by full counterfactual replay of each accepted plan."""
import sys
import time
from pathlib import Path
import numpy as np
import torch as t
from core38 import D, LOOP, SPEC, SEEDS, save, load, read, write, signed, sha, raw, physical, checked
import planner38 as plan
import closed38 as oracle
from closed38 import T, EPS, WORK, costs, advance, begin

REQUEST = (0,4,8,12)
TRACE = WORK/"traces"
TRACE.mkdir(exist_ok=True)


def episode(tag,name,net,lag,rule,view,hidden,solve=plan.solve,check=False):
    target = view["ref"][:,:T]
    n = len(target)
    commands,packets = view["cmd"].copy(),view["packet"].copy()
    fit = {k:v for k,v in view.items() if k.startswith("fit_")}
    state = begin(view,hidden)
    offsets = np.zeros((n,T),"f")
    records,history,offers,plans,seconds = [],[],[],[],[]
    for start,stop in zip(REQUEST,(*REQUEST[1:],T)):
        clock = time.monotonic()
        policy,decision,delta = solve(name,net,commands,packets,fit,target[:,start:],
                                      offsets[:,start:],lag,rule,check=check)
        seconds.append(time.monotonic()-clock)
        assert policy.shape==(n,T-start)
        np.testing.assert_array_equal(policy[:,:lag],offsets[:,start:start+lag])
        offsets[:,start:] = policy
        plans.append(offsets.copy())
        records.append(decision)
        offers.append(delta)
        # After locking this decision, physics generates the next packet only for the issued policy.
        y,r,state = advance(tag,state,target[:,start:stop],hidden["z"],hidden["noise"][:,start:stop],
                            offsets[:,None,start:stop],start)
        history.append(y[:,0])
        commands = np.concatenate([commands,y[:,0,:,0]],1)
        packets = np.concatenate([packets,r[:,0]],1)
    trace = np.concatenate(history,1)
    if SPEC[tag][3]=="future":
        at = hidden["z"][1::2,16]-SPEC[tag][2]
        mask = np.arange(T)[None,:]<=at[:,None]
        np.testing.assert_allclose(trace[::2,:,0][mask],trace[1::2,:,0][mask],atol=1.e-6,rtol=0.)
        for j,tick in enumerate(REQUEST):
            same = tick<=at
            np.testing.assert_allclose(plans[j][::2][same],plans[j][1::2][same],atol=1.e-6,rtol=0.)
    return dict(trace=trace,plans=np.stack(plans,1),decision=np.stack(records,1),
                offers=np.stack(offers,1),query_seconds=np.array(seconds))


def replay(tag,trial,view,h,lag,base=None):
    """No replay value is used by the solver. Pi_0 is dev, pi_r commits all edits through r."""
    plans = trial["plans"]
    proposed = np.concatenate([np.zeros_like(plans[:,:1]),plans],1)
    ref = view["ref"][:,:T].astype("d")
    values = advance(tag,begin(view,h),ref,h["z"],h["noise"][:,:T],proposed)[0]
    np.testing.assert_array_equal(values[:,-1],trial["trace"])
    if base is not None:
        np.testing.assert_array_equal(values[:,0],base["baseline"])
        np.testing.assert_allclose(values[:,0,:lag],trial["trace"][:,:lag],atol=0.,rtol=0.)
    for j,k in enumerate(REQUEST):
        np.testing.assert_array_equal(values[:,j,:k+lag],values[:,j+1,:k+lag])
    price = costs(values,ref,h["past"])
    delta = np.diff(price,axis=1)
    delta[...,0] *= -1
    total = price[:,-1]-price[:,0]
    total[:,0] *= -1
    np.testing.assert_allclose(delta.sum(1),total,atol=2.e-12,rtol=1.e-11)
    different = abs(values[:,1:,:,0]-values[:,:-1,:,0])>EPS
    first = np.where(different.any(-1),different.argmax(-1),-1)
    change = abs(values[:,-1,:,0]-values[:,0,:,0])>EPS
    fork = np.where(change.any(-1),change.argmax(-1),-1)
    # An unissued schedule is not a realised change.
    assert (first[different.any(-1)]>=0).all()
    if base is not None:
        sel = trial["decision"][:,0,0].astype(int)
        expected = base[f"cost_{lag}"][np.arange(len(sel)),sel]
        np.testing.assert_allclose(price[:,1],expected,rtol=0.,atol=1.e-10)
    return dict(total=total,baseline=price[:,0],marginal=delta,first=first,fork=fork)


def token(tag,name,seed,lag,rule):
    return f"{tag}_{name}_{seed}_{lag}_{rule}"


def paths(tag,name,seed,lag,rule):
    key = token(tag,name,seed,lag,rule)
    return TRACE/(key+".npz"),TRACE/(key+"_ledger.npz"),TRACE/(key+".json")


def run(tag,name,seed,lag,rule):
    assert tag in (*LOOP,"risk1","risk2","price","margin")
    assert seed in plan.METHODS[name] and rule in plan.RULES and lag in (0,4)
    files = paths(tag,name,seed,lag,rule)
    source = dict(implementation=signed(__file__,oracle.__file__,oracle.sim.__file__),
                  estimator=plan.signature(name,seed),visible=sha(raw(tag)),teacher=sha(raw(tag,"teacher")),
                  bank=sha(physical(tag)))
    if files[2].exists():
        stored = read(files[2])
        assert stored["source"]==source and stored["trajectory"]==sha(files[0]) and stored["ledger"]==sha(files[1])
        return
    start = time.monotonic()
    v = plan.visible(tag)
    h = checked(tag,"teacher",("x","z","past","noise"))
    net = plan.make(name,seed)
    trial = episode(tag,name,net,lag,rule,v,h)
    save(files[0],**trial)
    receipt = sha(files[0])
    # The first-request oracle is read only after every decision and trajectory is locked.
    base = oracle.verify(tag) if tag in LOOP else None
    out = replay(tag,load(files[0]),v,h,lag,base)
    save(files[1],**out)
    stamp = dict(tag=tag,method=name,seed=seed,lag=lag,rule=rule,source=source,
                 seconds=time.monotonic()-start,parents=len(v["cmd"])//2,
                 trajectory=receipt,ledger=sha(files[1]),peak_mib=t.cuda.max_memory_allocated()/2**20)
    write(files[2],stamp)
    print(token(tag,name,seed,lag,rule),stamp["parents"],round(stamp["seconds"],2),stamp["peak_mib"],flush=True)


def check(names):
    tag = "pilot_shift"
    v = plan.visible(tag,8)
    h = {k:a[:8]for k,a in checked(tag,"teacher",("x","z","past","noise")).items()}
    out = []
    for name in names:
        seed = plan.METHODS[name][0]
        net = plan.make(name,seed)
        for lag,rule in [(4,"reserve"),(0,"mean")]:
            result = episode(tag,name,net,lag,rule,v,h,check=True)
            ledger = replay(tag,result,v,h,lag)
            assert (ledger["fork"]>=-1).all()
            out.append(dict(method=name,lag=lag,rule=rule,parents=4,segments=4,
                            ledger_max=float(abs(ledger["marginal"].sum(1)-ledger["total"]).max())))
            print(name,lag,rule,"verified",flush=True)
    write(WORK/("controller_check_"+names[0]+".json"),dict(tests=out,code=signed(__file__,plan.__file__)))


if __name__=="__main__":
    plan.frozen.setup()
    if sys.argv[1]=="check":
        check(sys.argv[2:])
    else:
        for tag in sys.argv[5:]:
            run(tag,sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
