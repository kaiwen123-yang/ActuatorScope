"""Training-only, matched, two-stage mechanical intervention screen with a late sign cue."""
from base39 import *
from scipy.special import expit
import prepare_score39 as old
import prepare_truth39 as physical
import probe_data39 as observation
from prepare_truth39 import d,sim,u,menu,independent,laws37
from jobs39 import job,run

ROOT=OUT/"phase"
for folder in ("screen","report"):
    (ROOT/folder).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
SCREEN=ROOT/"screen"
PILOT=R/"phase_pilot.json"
LEVELS=("payload","transport")
AMPS=("full","half")
OPTIONS=("local","lead","wide")
SHAPES=("value","qualified","gain")
TAGS=d.TRAIN[:2]
SOURCES=[Path(v.__file__)for v in (d,sim,old,physical,u,independent,observation)]
LEADS=(.25,.65,1.05,1.45)
FACTORS=(-.18,-.12,-.06,0.)


def source():
    return {**old.source(),**signed(__file__,*SOURCES)}


def delays(k,count):
    rng=np.random.default_rng([393940,d.SPEC[k][0]])
    return np.column_stack((rng.integers(1,4,count),rng.integers(16,19,count)))


def responses(ref,kind):
    # At this stage both future directions are alternatives. The locked prefix is shared.
    n=len(ref)
    assert ref.shape==(n,2,20)
    if kind=="local":
        return np.broadcast_to(menu()[None,None],(n,2,17,20))
    cap=.012 if kind=="lead"else .0294
    assert kind in OPTIONS
    t=np.arange(20)
    out=[np.zeros_like(ref)]
    for step in LEADS:
        x=np.minimum(t+step,19.)
        i=x.astype(int)
        moving=(1.-x+i)*ref[:,:,i]+(x-i)*ref[:,:,(i+1).clip(max=19)]
        for h in FACTORS:
            delta=(moving-ref)+h*ref
            delta[:,:,0]=0.
            out.append(delta.clip(-cap,cap))
    result=np.stack(out,2).astype("f")
    assert not result[...,0].any()
    assert abs(result).max()<=cap+1.e-7
    return result


def prepare(kind,z,x,commands,observed,noise,sub=4):
    n=len(x)
    duplicate=lambda a:np.repeat(a,14,0)
    params=np.repeat(z[:,None],7,axis=1).reshape(-1,31)
    u0=np.broadcast_to(commands[None,:,None],(n,7,2,8)).reshape(n*14,8)
    last=duplicate(observed)
    assert abs(np.diff(u0,axis=1,prepend=last[:,None])).max()<=.0470001
    final,y,g,_=u.simulate(kind,params,u0,duplicate(x),last,160,sub,True)
    rx=u.basic.ref.receive(y,duplicate(noise[:,:8])).reshape(n,7,2,8,3)
    body=np.concatenate([u0[...,None],y[...,:6],g],-1).reshape(n,7,2,8,13)
    return dict(sensor=rx,end=final.reshape(n,7,2,10),body=body)


def continue_task(kind,target,z,state,first,noise,history,schedule,sub=4,details=False):
    n=len(target)
    owner,p,t,w,j=np.indices((n,7,2,2,17)).reshape(5,-1)
    params=z[owner,w]
    x=state[owner,p,w]
    packet=first["sensor"][owner,p,w,-1]
    a=first["body"][owner,p,w]
    prior=a[:,-1,0]
    ref=target[owner,t]
    actions=schedule[owner,t,j]
    eps=noise[owner,8:]
    rows=[]
    for s in range(20):
        cmd,_=laws37.reference_action(laws37.CONTINUE,packet,ref[:,s],0.,prior,actions[:,s])
        assert abs(cmd).max()<=.1500001 and abs(prior-cmd).max()<=.0470001
        x,b,g,_=u.simulate(kind,params,cmd[:,None],x,prior,168+s,sub,True)
        packet=u.basic.ref.receive(b[:,0],eps[:,s])
        rows.append(np.column_stack((cmd,b[:,0,:6],g[:,0])))
        prior=cmd
    next_phase=np.stack(rows,1)
    full=np.concatenate([a,next_phase],1)
    goal=np.column_stack((np.zeros((len(ref),8)),ref))
    past=history[owner]
    c=sim.costs(full[:,None],goal,past)[:,0]
    np.testing.assert_allclose(c,independent.recompute(full,past,goal),atol=1.e-9,rtol=0.)
    np.testing.assert_array_equal(c[:,11],full[:,:,9].max(1))
    c=c.reshape(n,7,2,2,17,13)
    sent=next_phase[...,0].reshape(n,7,2,2,17,20)
    np.testing.assert_array_equal(sent[...,0],np.broadcast_to(sent[...,:1,0],sent[...,0].shape))
    duplicates=(sent==sent[...,:1,:]).all(-1).sum(-1)-1
    if details:
        return c,dict(commands=sent.astype("f"),
                 signals=next_phase[...,4:7].reshape(n,7,2,2,17,20,3).astype("f"))
    return c,duplicates


def hidden(tag,mechanism):
    h=d.get(tag,True)
    z=h["z"][0].copy()
    assert mechanism in LEVELS
    if mechanism=="transport":
        z[...,15]=z[...,0]
        z[...,22]=delays(tag,len(z))
    return {**h,"z":z}


def binary(head):
    # Exact two-hypothesis label likelihood given the two true simulated trajectories.
    v=head["sensor"]
    means=head["body"][...,1:4]
    ll=observation.log_bin(v[:,:,:,None],means[:,:,None]).sum((-1,-2))
    probability=expit(ll[:,:,:,1]-ll[:,:,:,0])
    return np.minimum(probability,1.-probability).mean(2)


def files(k,law,amp,menu0):
    a=SCREEN/f"{k}_{law}_{amp}_{menu0}"
    return a.with_suffix(".csv"),a.with_suffix(".json")


def calculate(k,mechanism,amp,scheme,pilot=False):
    v=d.get(k)
    h=hidden(k,mechanism)
    n=8 if pilot else len(v["cmd"])
    z=h["z"][:n]
    kind=d.KINDS[k]
    pulse=d.ACTIONS*(1. if amp=="full"else .5)
    first=prepare(kind,z,h["x"][:n],pulse,v["cmd"][:n,-1],h["noise"][:n])
    eq=(first["sensor"][:,:,0]==first["sensor"][:,:,1]).all((2,3))
    error=binary(first)
    schedule=responses(v["options"][:n],scheme)
    results=[]
    duplicate=[]
    gap=0.
    for j in range(0,n,24):
        use=slice(j,min(j+24,n))
        cut={name:q[use]for name,q in first.items()}
        args=kind,v["options"][use],z[use],cut["end"],cut,h["noise"][use],h["past"][use],schedule[use]
        c,repeat=continue_task(*args)
        results.append(c)
        duplicate.append(repeat)
        if pilot:
            f=prepare(kind,z,h["x"][:n],pulse,v["cmd"][:n,-1],h["noise"][:n],8)
            b,_=continue_task(kind,v["options"][:n],z,f["end"],f,h["noise"][:n],
                              h["past"][:n],schedule,8)
            gap=float(abs(c[...,11]-b[...,11]).max())
    prices=np.concatenate(results)
    repeat=np.concatenate(duplicate)
    if mechanism=="payload"and amp=="full"and scheme=="local":
        baseline=physical.charges(k,"early",True)[:n]
        np.testing.assert_array_equal(prices,baseline)
        assert (repeat>=1).all()
    rows=[]
    for name,values in zip(SHAPES,old.actual_cost(prices)[:3],strict=True):
        upper,_=old.limit(values,eq)
        for j in range(n):
            row=dict(group=k,program=kind,mechanism=mechanism,pulse=amp,menu=scheme,measure=name,
               parent=j,duplicated=repeat[j].mean(),**{s:float(z[j])for s,z in upper.items()})
            for level in range(4):
                p=[0]if not level else [2*level-1,2*level]
                row["ambiguity_"+str(level)]=error[j,p].mean()
            rows.append(row)
    if not pilot:
        f,r=files(k,mechanism,amp,scheme)
        export(f,rows)
        write(r,dict(prior=sha(d.files(k)[2]),grid=sha(f),source=source(),parents=n,candidates=476*n))
    print(k,mechanism,amp,scheme,n,gap,flush=True)
    return gap


def pilot():
    gaps=[]
    for m in LEVELS:
        for a in AMPS:
            for o in OPTIONS:
                gaps.append(calculate(d.PILOT,m,a,o,True))
    write(PILOT,dict(source=source(),cells=len(gaps),old_equal=True,peak_difference=max(gaps)))


def summary():
    totals=[]
    ledger=[]
    signatures={}
    for m in LEVELS:
        for a in AMPS:
            for o in OPTIONS:
                rows=[]
                for k in TAGS:
                    f,r=files(k,m,a,o)
                    q=read(r)
                    assert q["grid"]==sha(f)and q["source"]==source()and q["prior"]==sha(d.files(k)[2])
                    rows+=table(f)
                    signatures[r.name]=sha(r)
                for driver in (*[d.KINDS[k]for k in TAGS],"both"):
                    for measure in SHAPES:
                        take=[x for x in rows if x["program"]in (driver,)or driver=="both"]
                        take=[x for x in take if x["measure"]==measure]
                        assert len(take)==(1024 if driver=="both"else 512)
                        record=dict(mechanism=m,pulse=a,menu=o,measure=measure,program=driver,parents=len(take))
                        for label in list(rows[0])[7:]:
                            record[label]=np.mean([float(y[label])for y in take])
                        totals.append(record)
    assert len(totals)==108
    export(R/"phase_screen.csv",totals)
    write(R/"phase_check.json",dict(source=source(),groups=signatures,prior=sha(PILOT),parents=1024,
                                    trajectories=1024*12*476))
    print(len(totals),flush=True)


def graph():
    keys=[]
    for k in TAGS:
        for m in LEVELS:
            for a in AMPS:
                for o in OPTIONS:
                    name=f"{k}_{m}_{a}_{o}"
                    keys.append(name)
                    yield job(name,["phase_screen39.py","cell",k,m,a,o],files(k,m,a,o),sources=SOURCES,
                         inputs=[d.files(k)[-1],physical.TRAINED,PILOT])
    yield job("summary",["phase_screen39.py","summary"],[R/"phase_screen.csv",R/"phase_check.json"],
              deps=keys,sources=SOURCES,inputs=[PILOT])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="cell":
        calculate(*sys.argv[2:])
    elif cmd=="queue":
        assert read(PILOT)["source"]==source()
        run("phasescreen",graph(),dict(cpu=7,gpu=1),check="--check"in sys.argv)
    else:
        {"test":pilot,"summary":summary}[cmd]()
