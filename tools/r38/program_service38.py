"""Single-CPU implementation check on GPU histories, then a distinct measured closed-loop test."""
import csv
import sys,time
import numpy as np
import torch as t
import program_cpu38 as cpu
import program_control38 as c
import program_replay38 as replay
from program_data38 import U,S,KINDS,LOOP,SPEC,assign,data
from core38 import D,DOC,SRC,sha,load,read,save,write,signed,SEEDS
import latent_online38 as meter
import closed38 as sim
import laws37
from after38 import wait_stage,run
from queue38 import add,test

ROOT=cpu.ROOT
LIMIT=8
COUNT=48
METHODS=(("guard","drive"),("guard","fixed"),("guard","worlds"),("guard","nodiff"),("native","drive"))
RESULTS=("program_cpu_match","program_cpu_results","program_cpu_latency","program_cpu_costs")


def version():
    return {**cpu.version(),**signed(__file__,meter.__file__,replay.__file__)}


def sign():
    return dict(source=version(),lock=sha(c.LOCK),pilot=sha(S/"cpu_pilot.json"),
          keys={m:c.sign(m)for m in (*c.MODELS,"original")})


def cpu_models(names):
    return {(m,s):cpu.fetch(m,s) for m in names for s in SEEDS}


def subset(tag,kind,sec):
    return [c.subset(c.pred.profile(data(tag,gold),KINDS.index(kind)),sec)for gold in (False,True)]


def message(y,h):
    return c.plant.basic.ref.receive(y[...,1:4],h["noise"][:,:20])


def confirm(method,rule,model,heads,v,h,trace,plans,decision,allowed,risk):
    history=c.legal(v)
    dev=cpu.Device(model,method)
    dev.warm(history,0)
    u,y=v["cmd"][0,-1],v["packet"][0,-1]
    actual=message(trace[None],h)[0]
    aug=dict(**history)
    aug.update(cmd=np.hstack([v["cmd"],trace[None,:,0]]),packet=np.concatenate([v["packet"],actual[None]],1))
    check=c.pred.model.features(aug)[0]if method not in c.pred.OLD else None
    offsets=np.zeros(20,"f")
    rows=[]
    for tick in range(13):
        x=dev.absorb(u,y)
        if check is not None:
            np.testing.assert_array_equal(x,check[159+tick])
        if tick in c.ORDERS:
            i=c.ORDERS.index(tick)
            a,k,ok,pr=dev.solve(v["ref"][0,tick:20],offsets[tick:],rule,heads)
            np.testing.assert_array_equal(a[:1],offsets[tick:tick+1])
            # Comparison applies the previous committed command, so both implementations have
            # an identical physical packet for the first instant at which modification is possible.
            sent=lambda val:laws37.reference_action(laws37.CONTINUE,actual[tick],float(v["ref"][0,tick+1]),
                                                    0.,trace[tick,0],float(val))[0]
            b=plans[i,tick:]
            np.testing.assert_allclose(sent(b[1]),trace[tick+1,0],atol=5.e-15,rtol=0.)
            row=(float(k!=int(decision[i,0])),int((ok!=allowed[i]).sum()),
                int((ok!=allowed[i]).any()),int(((pr<=.15)!=(risk[i]<=.15)).sum()),
                abs(pr-risk[i]).max(),abs(a-b).max(),abs(sent(a[1])-trace[tick+1,0]))
            rows.append(row)
            offsets=plans[i].copy()
        u,y=trace[tick,0],actual[tick]
    return np.asarray(rows)


def matchfile(tag,kind):
    return ROOT/f"match_{tag}_{kind}.json"


def match(tag,kind):
    assert tag in LOOP and kind in KINDS
    heads=cpu.setup()
    assert read(S/"cpu_pilot.json")["code"]==cpu.version()
    nets=cpu_models((*c.MODELS,"original"))
    before=sign()
    v,h=subset(tag,kind,slice(0,2*LIMIT))
    head=read(c.LOCK)
    sel=assign(tag)
    result=[]
    for rule,m in c.JOBS:
        a=replay.read_cell(rule,m,tag,kind,head)
        records=[]
        for j in range(2*LIMIT):
            views=[c.subset(x,slice(j,j+1))for x in (v,h)]
            records.append(confirm(m,rule,nets[m,int(sel[j])],heads,*views,
                 *[a[k][j]for k in ("trace","plans","decision","allowed","risk")]))
        b=np.concatenate(records)
        result.append(dict(group=tag,profile=kind,rule=rule,model=m,parents=LIMIT,
                 requests=len(b),options=len(b)*17,choice=int(b[:,0].sum()),mask=int(b[:,1].sum()),
                 mask_requests=int(b[:,2].sum()),risk_threshold=int(b[:,3].sum()),
                 probability_max=b[:,4].max(),schedule_max_rad=b[:,5].max(),
                 command_max_rad=b[:,6].max(),above_1urad=int((b[:,6]>1.e-6).sum())))
        print(rule,m,len(result),flush=True)
    assert sign()==before
    write(matchfile(tag,kind),dict(source=before,values=result))


def stream(net,heads,m,rule,kind,v,h,live):
    timer=time.perf_counter
    device=cpu.Device(net,m)
    z=timer()
    device.warm(c.legal(v),0)
    warm=(timer()-z)*1.e3
    state=c.score.start(v,h)
    u,y=state[1][0],state[2][0]
    plans=[]
    issued=[]
    ticks=[]
    updates=[]
    busy=0.
    seq=np.zeros(20,"f")
    goal=v["ref"][0,:20]
    for tick in range(20):
        backlog=max(0.,busy-tick*20.)
        z=timer()
        device.absorb(u,y)
        elapsed=(timer()-z)*1.e3
        updates.append(elapsed)
        seconds=0.
        skipped=tick in c.ORDERS and backlog>0 and live
        k=-1
        if tick in c.ORDERS and not skipped:
            z=timer()
            plan,k,_,_=device.solve(goal[tick:],seq[tick:],rule,heads)
            seconds=(timer()-z)*1.e3
            np.testing.assert_array_equal(plan[:1],seq[tick:tick+1])
        finish,ontime=meter.clock(busy,tick,elapsed,seconds,1)
        if tick in c.ORDERS:
            delivered=not live or (not skipped and ontime)
            if delivered:
                seq[tick:]=plan
            ticks.append([tick,elapsed,seconds,backlog,k,int(skipped),int(not ontime and not skipped),int(delivered)])
            plans.append(seq.copy())
        busy=finish if live else 0.
        a,packet,state=c.score.execute(kind,v,h,laws37.CONTINUE,seq[None,tick:tick+1],tick,state)
        u,y=a[0,0,0],packet[0,0]
        issued.append(a[0,0])
    return dict(trace=np.stack(issued),plans=np.stack(plans),times=np.array(ticks),updates=np.array(updates),warm=warm)


def tracefile(tag,kind):
    return ROOT/f"service_{tag}_{kind}.npz"


def time_case(tag,kind,heads,nets,before):
    f=tracefile(tag,kind)
    stamp=f.with_suffix(".json")
    if stamp.exists():
        assert read(stamp)["source"]==before and read(stamp)["sha"]==sha(f)
        return
    ids=slice(2*LIMIT,2*(LIMIT+COUNT))
    v,h=subset(tag,kind,ids)
    seed=assign(tag)[ids]
    assert len(seed)==COUNT*2
    order=np.random.default_rng([3900351,SPEC[tag][0],KINDS.index(kind)])
    fields={}
    sequence=[]
    for i in range(COUNT):
        perm=order.permutation(len(METHODS))
        sequence.append(perm)
        for j in perm:
            rule,m=METHODS[j]
            for row in (2*i,2*i+1):
                vv,hh=[c.subset(x,slice(row,row+1))for x in (v,h)]
                for live in order.permutation(2):
                    result=stream(nets[m,int(seed[row])],heads,m,rule,kind,vv,hh,bool(live))
                    for k,value in result.items():
                        if k not in fields:
                            fields[k]=np.empty((len(METHODS),COUNT*2,2,*np.shape(value)),dtype=np.asarray(value).dtype)
                        fields[k][j,row,live]=value
                if not fields["times"][j,row,1,:,5:7].any():
                    np.testing.assert_array_equal(fields["trace"][j,row,0],fields["trace"][j,row,1])
        if i%12==11:
            print(tag,kind,i+1,flush=True)
    save(f,order=np.asarray(sequence),**fields)
    write(stamp,dict(source=before,sha=sha(f),parents=COUNT,methods=METHODS))


def timed(tag):
    assert tag in LOOP
    heads=cpu.setup()
    nets=cpu_models(sorted({m for _,m in METHODS}))
    before=sign()
    for kind in KINDS:
        time_case(tag,kind,heads,nets,before)
    assert sign()==before


def report():
    matches=[]
    scores=[]
    timings=[]
    costs=[]
    artifacts={}
    before=sign()
    for tag in LOOP:
        for kind in KINDS:
            q=matchfile(tag,kind)
            assert read(q)["source"]==before and len(read(q)["values"])==28
            matches.extend(read(q)["values"])
            f=tracefile(tag,kind)
            b=f.with_suffix(".json")
            assert read(b)["source"]==before and read(b)["sha"]==sha(f)
            artifacts[q.name]=sha(q)
            artifacts[b.name]=sha(b)
            r=load(f)
            v,h=subset(tag,kind,slice(2*LIMIT,2*(LIMIT+COUNT)))
            y0,dev=replay.baseline(kind,v,h)
            goal=v["ref"][:,:20].astype("d")
            for j,(rule,m)in enumerate(METHODS):
                real=replay.replay(kind,v,h,r["plans"][j,:,:,-1])
                np.testing.assert_array_equal(real,r["trace"][j])
                price=sim.costs(real,goal,h["past"])
                for flag,mode in enumerate(("nominal","measured")):
                    times=r["times"][j,:,flag]
                    update=r["updates"][j,:,flag]
                    target=price[:,flag]
                    changed=(abs(real[:,flag,:,0]-y0[:,:,0])>sim.EPS).any(-1)
                    bad=(target[:,1:]-dev[:,1:]>sim.EPS).any(1)
                    trigger=int(changed.reshape(-1,2).any(1).sum())
                    risky=int((bad&changed).reshape(-1,2).any(1).sum())
                    info=dict(group=tag,profile=kind,rule=rule,model=m,mode=mode,parents=COUNT)
                    skip=times[...,5]>0
                    late=times[...,6]>0
                    assert not (skip&late).any()
                    if flag:
                        np.testing.assert_array_equal(times[...,7].astype(bool),~(skip|late))
                    scores.append(dict(**info,requests=skip.size,solved=int((~skip).sum()),skips=int(skip.sum()),
                           late=int(late.sum()),delivered=int(times[...,7].sum()),triggers=trigger,
                           bad_active=risky,conditional=risky/trigger if trigger else "",
                           **meter.metrics(target,dev)))
                    for name,t in (("warm",r["warm"][j,:,flag]),("update",update),("plan",times[...,2][~skip]),
                               ("request",times[...,1:4].sum(-1)[~skip])):
                        if t.size:
                            timings.append(dict(**info,part=name,count=t.size,p50_ms=np.median(t),
                                p95_ms=np.quantile(t,.95),p99_ms=np.quantile(t,.99),max_ms=t.max(),
                                mean_ms=t.mean()))
                    for l,k in enumerate(sim.COST_NAMES[1:],1):
                        d=target[:,l]-dev[:,l]
                        costs.append(dict(**info,cost=k,mean=d.mean(),worst=d.max(),
                             affected=int((d.reshape(-1,2)>sim.EPS).any(1).sum())))
    assert len(matches)==448 and len(scores)==160 and len(costs)==1920
    assert sum(v["requests"]for v in matches)==28672
    assert sum(v["requests"]for v in scores)==61440
    results={}
    for name,table in zip(RESULTS,(matches,scores,timings,costs),strict=True):
        f=S/(name+".csv")
        sim.export(f,table)
        results[f.name]=sha(f)
    write(S/"cpu_result.json",dict(source=version(),lock=sha(c.LOCK),files=artifacts,tables=results,
          matched=28672,parents_match=32,parents_service=192,requests=61440,trajectories=15360))
    print("verified",len(matches),len(scores),flush=True)


def pilot():
    assert meter.clock(0.,0,.5,19.5,1)==(20.,True)
    assert not meter.clock(0.,0,.5,19.51,1)[1]
    heads=cpu.setup()
    v,h=c.pilot_case()
    rows=[]
    t.manual_seed(6101)
    for rule,m in METHODS:
        net=cpu.model.Joint(m).eval()
        for j in (0,2,4,6):
            vv,hh=[c.subset(x,slice(j,j+1))for x in (v,h)]
            for flag in (False,True):
                y=stream(net,heads,m,rule,"standard",vv,hh,flag)
                diff=replay.replay("standard",vv,hh,y["plans"][None,-1:])[0,0]-y["trace"]
                assert not diff.any()
                rows.append(y["times"].shape[0])
    write(S/"service_pilot.json",dict(source=version(),queries=sum(rows),arms=len(rows)))
    print("service",sum(rows),len(rows))


def graph():
    g={}
    extra=("program_cpu38.py","program_control38.py","program_score38.py","program_predict38.py","program_replay38.py",
           "program_data38.py","program_mechanics38.py","program_observer38.py","latent_cpu38.py","latent38.cu",
           "latent_online38.py","closed38.py","latent_risk_fit38.py","latent_planner38.py","direction38.py")
    add(g,"up_cpu_probe",["program_cpu38.py"],["program/results/cpu_pilot.json"],["up_totals"],
         cpu=2,gpu=4800,ram=3900,sources=extra)
    add(g,"up_cpu_stream",["program_service38.py","pilot"],["program/results/service_pilot.json"],
        ["up_cpu_probe"],cpu=2,ram=3000,sources=extra)
    matches=[]
    for tag in LOOP:
        for kind in KINDS:
            k="up_cpu_match_"+tag+"_"+kind
            add(g,k,["program_service38.py","match",tag,kind],
                 ["program/cpu/"+matchfile(tag,kind).name],["up_cpu_stream"],cpu=2,ram=3700,sources=extra)
            matches.append(k)
    before=matches
    for tag in LOOP:
        k="up_cpu_time_"+tag
        items=[str(tracefile(tag,kind).with_suffix("."+s).relative_to(D))for kind in KINDS for s in ("npz","json")]
        add(g,k,["program_service38.py","timed",tag],items,before,cpu=2,ram=3500,disk=75,sources=extra)
        before=[k]
    add(g,"up_cpu_totals",["program_service38.py","report"],
        ["program/results/"+k+".csv"for k in RESULTS]+["program/results/cpu_result.json"],
        before,cpu=3,ram=4200,sources=extra)
    old={}
    for name in ("program_training","program_forecast","program_control"):
        old.update(read(DOC/(name+".json")))
    print(len(g),test({**old,**g})-test(old))
    write(DOC/"program_cpu.json",g)


if __name__=="__main__":
    if sys.argv[1]=="after":
        if len(sys.argv)>2:
            wait_stage(sys.argv[2])
        run("chain38.py","after","program_control","program_cpu","--slots","6")
    else:
        dict(match=match,timed=timed,report=report,graph=graph,pilot=pilot)[sys.argv[1]](*sys.argv[2:])
