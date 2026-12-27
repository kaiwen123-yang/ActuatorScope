"""Single-device timing only. Each policy executes twice, with and without measured delay."""
from base39 import *
import time,platform
import torch as t
from device39 import Device,setup,core,sources
from clock_data39 import ROOT,get,NAMES,HELD,TIMED,s
from loop39 import execute,validate,older,replay,profile,subset,CLOCK,laws

MODELS=("joint","single","neural")
CASES=(("joint","strict15",False),("joint","strict15",True),("joint","native",True),
       ("single","strict15",False),("neural","strict15",False))
STAMPS=("update_ms","plan_ms","return_ms","lateness_ms","expired","skipped","nonzero_plan","changed","branches")
SEED=6101
DUE=20.


def version():
    return {**sources(),**signed(__file__,SRC/"clock_data39.py",SRC/"loop39.py",replay.__file__),
            "input":sha(ROOT/"groups.json"),
            "weights":{k:sha(core.files(k,SEED)[0])for k in MODELS}}


def subgroup(tag,kind,left,n):
    right=left+n
    j=s.u.KINDS.index(kind)
    assert read(ROOT/"groups.json")["sources"][tag]==sha((ROOT/(tag+".json")))
    return tuple(subset(profile(get(tag,b),j),slice(2*left,2*right))for b in (False,True))


def prime(net,v):
    x=older.legal(v)
    dev=Device(net)
    dev.prime(dict(x,cmd=x["cmd"][:,:156],packet=x["packet"][:,:156]))
    return dev


def blocks(v,trace,packets,tick):
    if tick==0:
        return v["cmd"][0,-4:],v["packet"][0,-4:]
    return trace[tick-4:tick,0],packets[tick-4:tick]


def equal(a,b):
    for k in ("choice","action","allowed","considered","delta"):
        np.testing.assert_array_equal(a[k],b[k])
    use=a["considered"]
    if len(use)>1:
        np.testing.assert_array_equal(a["risk"][use],b["risk"][use])


@t.inference_mode()
def parity(v,h,kind,name,rule,cpu,gpu):
    actual=execute(name,gpu,rule,None,kind,v,h)
    validate(kind,v,h,actual)
    signals=s.u.basic.ref.receive(actual["trace"][...,1:4],h["noise"][:,:20])
    rows=[]
    history=older.legal(v)
    neutral=older.advance(history,actual["trace"],signals)
    full=core.prev.base.features(neutral)
    for r in range(len(v["cmd"])):
        a=subset(v,slice(r,r+1))
        dev=prime(cpu,a)
        x=actual["trace"][r]
        last=np.zeros(20,"f")
        for j,tick in enumerate(CLOCK):
            z=dev.update(*blocks(a,x,signals[r],tick))
            np.testing.assert_array_equal(z,full[r,156+tick:160+tick])
            goal=a["ref"][0,tick:20]
            d=dev.choose(goal,last[tick:],rule,False)
            fast=dev.choose(goal,last[tick:],rule,True)
            equal(d,fast)
            plan=actual["plans"][r,j]
            sel=actual["choice"][r,j]
            value=d["action"]
            assert value[0]==last[tick]
            def sent(offset):
                return laws.reference_action(laws.CONTINUE,signals[r,tick],float(goal[1]),0.,
                                             x[tick,0],float(offset))[0]
            np.testing.assert_allclose(sent(plan[tick+1]),x[tick+1,0],atol=5.e-15,rtol=0.)
            rows.append(dict(row=r,tick=tick,different_choice=int(d["choice"]!=sel),
                different_count=int(d["allowed"].sum()-1!=actual["count"][r,j]),
                branches=fast["branches"],same_pruning=1,max_plan_rad=float(np.max(abs(value-plan[tick:]))),
                applied_delta_rad=float(abs(sent(value[1])-sent(plan[tick+1])))))
            last=plan.copy()
    return rows


@t.inference_mode()
def identical():
    s.fit37.motor.setup()
    setup()
    rows=[]
    models={name:(core.fetch(name,SEED,"cpu"),core.fetch(name,SEED))for name in MODELS}
    for tag in NAMES:
        for kind in s.u.KINDS:
            v,h=subgroup(tag,kind,0,HELD)
            for name,rule,_ in (CASES[0],*CASES[2:]):
                values=parity(v,h,kind,name,rule,*models[name])
                rows.extend(dict(tag=tag,program=kind,model=name,rule=rule,**r)for r in values)
                print(tag,kind,name,rule,len(values),sum(r["different_choice"]for r in values),flush=True)
    assert len(rows)==4096
    export(ROOT/"parity.csv",rows)
    write(ROOT/"parity.json",dict(n=len(rows),signature=version(),data=sha(ROOT/"parity.csv")))


def tickms():
    return time.perf_counter_ns()*1.e-6


@t.inference_mode()
def operate(name,net,rule,prune,v,h,kind,live):
    start=tickms()
    dev=prime(net,v)
    warm=tickms()-start
    state=older.score.start(v,h)
    old=np.zeros(20,"f")
    issued=np.empty((20,13),"d")
    received=np.empty((20,3),"d")
    choices,times=[],[]
    ready=0.
    for tick,end in zip(CLOCK,(4,8,12,20),strict=True):
        now=tickms()
        dev.update(*blocks(v,issued,received,tick))
        after=tickms()
        delay=max(ready-tick*DUE,0.)if live else 0.
        skip=live and delay+after-now>DUE
        candidate=None if skip else dev.choose(v["ref"][0,tick:20],old[tick:],rule,prune)
        later=tickms()
        cost=later-now
        ready=tick*DUE+delay+cost
        late=live and ready>(tick+1)*DUE
        changed=False
        if not late:
            assert candidate is not None
            changed=bool(np.any(abs(old[tick:]-candidate["action"])>1.e-7))
            old[tick:]=candidate["action"]
        choices.append(old.copy())
        times.append([after-now,later-after,cost,delay,int(late),int(skip),
                    0 if candidate is None else int(candidate["choice"]!=0),int(changed),
                    0 if candidate is None else candidate["branches"]])
        # The simulation clock is independent of the host's total run time.
        a,b,state=older.score.execute(kind,v,h,laws.CONTINUE,old[None,tick:end],tick,state)
        issued[tick:end]=a[0]
        received[tick:end]=b[0]
    out=dict(warm=warm,plans=np.array(choices),trace=issued,times=np.asarray(times))
    return out


def file(tag,k):
    return ROOT/f"run_{tag}_{k}.npz"


@t.inference_mode()
def case(tag,kind,models,position):
    f=file(tag,kind)
    meta=f.with_suffix(".json")
    if meta.exists():
        m=read(meta)
        assert m["file"]==sha(f)and m["source"]==version()
        return
    v,h=subgroup(tag,kind,HELD,TIMED)
    random=np.random.default_rng([3908330,position])
    collected={}
    orders=[]
    n=len(v["cmd"])
    for j in range(0,n,2):
        order=random.permutation(len(CASES))
        orders.append(order)
        for key in order:
            m,rule,prune=CASES[key]
            for r in range(j,j+2):
                a,b=[subset(q,slice(r,r+1))for q in (v,h)]
                for live in random.permutation(2):
                    one=operate(m,models[m],rule,prune,a,b,kind,bool(live))
                    for k,x in one.items():
                        if k not in collected:
                            collected[k]=np.empty((len(CASES),n,2,*np.shape(x)),dtype=np.asarray(x).dtype)
                        collected[k][key,r,live]=x
    # Compare all non-expiring trajectories and all repeated paths without a missed deadline.
    for k in ("plans","trace"):
        np.testing.assert_array_equal(collected[k][0,:,0],collected[k][1,:,0])
    base=replay.baseline(kind,v,h)
    scores=[]
    for j in range(len(CASES)):
        ok=~collected["times"][j,:,1,:,4].astype(bool).any(1)
        np.testing.assert_array_equal(collected["trace"][j,ok,0],collected["trace"][j,ok,1])
        cells=[]
        for live in range(2):
            tape={k:collected[k][j,:,live]for k in ("plans","trace")}
            d=validate(kind,v,h,tape,base)
            cells.append(np.column_stack([d["change"][:,-1],d["active"][:,-1]]))
        scores.append(np.stack(cells,1))
    save(f,**collected,order=np.stack(orders),score=np.stack(scores),base=base[1])
    write(meta,dict(source=version(),file=sha(f),position=position,kind=kind,tag=tag))
    print(tag,kind,"expired",collected["times"][:,:,1,:,4].sum((1,2)).tolist(),flush=True)


def timing():
    setup()
    models={x:core.fetch(x,SEED,"cpu")for x in MODELS}
    v,h=subgroup(NAMES[0],s.u.KINDS[0],0,1)
    for m,r,p in CASES:
        operate(m,models[m],r,p,subset(v,slice(0,1)),subset(h,slice(0,1)),s.u.KINDS[0],True)
    begin=time.time()
    order=[(tag,k)for tag in NAMES for k in s.u.KINDS]
    order=[order[j]for j in np.random.default_rng(3908122).permutation(len(order))]
    for i,(tag,kind)in enumerate(order):
        case(tag,kind,models,i)
    write(ROOT/"time_lock.json",dict(start=begin,end=time.time(),source=version(),seed=SEED,models=CASES,fields=STAMPS,
         torch=str(t.__version__),machine=platform.machine(),files={file(tag,k).name:sha(file(tag,k))for tag,k in order}))


@t.inference_mode()
def pilot():
    setup()
    s.fit37.motor.setup()
    v,h=subgroup(NAMES[1],"unknown",0,2)
    for name,r,_ in (CASES[0],*CASES[2:]):
        cpu=core.fetch(name,SEED,"cpu")
        gpu=core.fetch(name,SEED,"cuda")
        out=parity(v,h,"unknown",name,r,cpu,gpu)
        print(name,r,len(out),sum(x["different_choice"] for x in out),flush=True)
        for prune in (False,True):
            a,b=[subset(q,slice(0,1))for q in (v,h)]
            out=operate(name,cpu,r,prune,a,b,"unknown",True)
            validate("unknown",a,b,dict(trace=out["trace"][None],plans=out["plans"][None]))
            print("calls",prune,np.round(out["times"][:,2],3),flush=True)
    write(ROOT/"service_pilot.json",dict(source=version(),rows=4))


if __name__=="__main__":
    mode=sys.argv[1]
    if mode!="pilot":
        assert read(ROOT/"service_pilot.json")["source"]==version()
    dict(pilot=pilot,match=identical,time=timing)[mode]()
