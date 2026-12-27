"""Freeze Q3's first routing choices and let four policies replan under different transmission profiles."""
from base39 import *
from jobs39 import job,run
import ramp39 as motor
import early_run39 as old
from ramp39 import TAGS,KINDS,WIDTH,ROOT,R,u,REPS,profile,sim,policy,PROOF
from early_run39 import gate,first,fc,core
import coupling39 as original
import torch as t

BASIC=("wait","strict03","strict15","review40")
METHODS=(*BASIC,"stress","local")
LOCK=ROOT/"first/frozen.json"
FINAL=ROOT/"roll/locked.json"
STATIC=[Path(q.__file__)for q in (motor,old,original,first,gate,policy)]
HISTORY=OUT/"state/coupling.report.json"


def source():
    return {**old.source(),**motor.source(),**signed(__file__,*STATIC)}


def visible(tag,j):
    v=profile(original.data(tag),j)
    a={k:z for k,z in v.items()if k.startswith("fit_")or k in ("cmd","packet")}
    a["ref"]=v["ref"][:,:20]
    assert len(a["cmd"])==1024
    for x in a.values():
        np.testing.assert_array_equal(x[::2],x[1::2])
    return a


def first_files(tag):
    return ROOT/"first"/(tag+".npz"),ROOT/"first"/(tag+".json")


def propose(tag):
    fc.setup()
    nets={s:core.fetch("joint",s)for s in SEEDS}
    ids=u.assign(tag)
    inputs=[]
    for j,kind in enumerate(KINDS):
        src=visible(tag,j)
        predictions={}
        for s in SEEDS:
            mask=np.flatnonzero(ids==s)
            p,err=first.inspect(nets[s],policy.subset(src,mask))
            for k,q in p.items():
                if k not in predictions:
                    predictions[k]=np.empty((1024,*q.shape[1:]),q.dtype)
                predictions[k][mask]=q
        for v in predictions.values():
            np.testing.assert_array_equal(v[::2],v[1::2])
        predictions["same"]=np.ones(1024,bool)
        inputs.append(predictions)
    combined={k:np.stack([x[k]for x in inputs])for k in inputs[0]}
    # Only the CPU readout used deterministic algorithms in the Q3 workflow.
    gate.fixed()
    route=[]
    for m in METHODS[4:]:
        z,index=gate.score(tag,m,combined)
        h=read(old.SELECTION)["selectors"][m]["tier"]
        level=read(gate.GATE)["levels"][m][h]
        assert h>=0
        decision=np.where(z>level,index,0)
        np.testing.assert_array_equal(decision[:,::2],decision[:,1::2])
        route.append(decision)
    a,r=first_files(tag)
    save(a,route=np.stack(route),picks=combined["picks"])
    write(r,dict(tag=tag,source=source(),q3=sha(old.SELECTION),data=sha(a)))
    print(tag,[int((x!=0).sum()) for x in route],flush=True)


def seal():
    stamps={}
    for k in TAGS:
        a,r=first_files(k)
        assert read(r)==dict(tag=k,source=source(),q3=sha(old.SELECTION),data=sha(a))
        stamps[k]=sha(r)
    write(LOCK,dict(source=source(),proof=sha(PROOF),signed=stamps))


def proposal(tag,j):
    f,r=first_files(tag)
    assert read(LOCK)["signed"][tag]==sha(r)and read(r)["data"]==sha(f)
    raw=load(f)
    return raw["route"][:,j],raw["picks"][j]


def files(tag,j,width):
    name=f"{tag}_{KINDS[j]}_{width}"
    return ROOT/"roll"/(name+".npz"),ROOT/"roll"/(name+".json")


@t.inference_mode()
def episode(net,kind,width,settings,v,h):
    mode,start,level=settings
    n=len(v["cmd"])
    limit=level/1000.
    state=policy.older.score.start(v,h)
    history=policy.older.legal(v)
    solver=policy.Stream("joint",net)
    charged=np.zeros(n)
    active=np.zeros((n,20),"f")
    traces=[]
    choices=[]
    for cut,stop in zip(policy.CLOCK,(4,8,12,20),strict=True):
        solver.observe(history)
        pick=np.zeros(n,dtype=int)
        if cut>=start:
            oldplan=active[:,cut:].copy()
            allowed=(limit-charged).clip(min=0.)if mode=="budget"else np.full(n,limit)
            setpoint,pick,cost=policy.admit(solver,v["ref"][:,cut:],oldplan,allowed,mode,np.zeros(n,bool))
            np.testing.assert_array_equal(setpoint[:,0],oldplan[:,0])
            np.testing.assert_array_equal(setpoint[pick==0],oldplan[pick==0])
            active[:,cut:]=setpoint
            charged+=cost
        trace,y,state=motor.execute(kind,width,v,h,active[:,cut:stop],cut,state)
        history=policy.older.advance(history,trace,y)
        traces.append(trace)
        choices.append(pick)
    if mode=="budget":
        assert (charged<=limit+1.e-7).all()
    return np.concatenate(traces,1),active,np.stack(choices,1)


def run_one(tag,j,width,mode,v,h,actors):
    n=len(v["cmd"])
    trace=np.empty((n,20,13))
    bias=np.empty((n,20),"f")
    picked=np.empty((n,4),int)
    ids=u.assign(tag)
    kind=KINDS[j]
    for s,net in actors.items():
        a=np.flatnonzero(ids==s)
        trace[a],bias[a],picked[a]=episode(net,kind,width,old.CODES[mode],policy.subset(v,a),policy.subset(h,a))
    start=policy.older.score.start(v,h)
    again=motor.execute(kind,width,v,h,bias,0,start)[0]
    np.testing.assert_array_equal(again,trace)
    when=h["z"][1::2,16]-160
    same=np.arange(20)[None]<=when[:,None]
    np.testing.assert_array_equal(trace[::2,:,0][same],trace[1::2,:,0][same])
    return trace,bias,picked


def roll(tag,j,width,pilot=False):
    fc.setup()
    actors={s:core.fetch("joint",s)for s in SEEDS}
    kind=KINDS[j]
    v=visible(tag,j)
    h=profile(original.data(tag,True),j)
    if pilot:
        route=np.zeros((2,1024),int)
        picks=None
    else:
        route,picks=proposal(tag,j)
    natural=original.get(tag,"dev")
    anchor=original.get(tag,"main")
    other=original.get(tag,"selected")
    rows=[]
    for i in range(1 if pilot else REPS):
        plant=dict(h,noise=original.repeat_noise(tag,i)if i else h["noise"][:,:20])
        zero=motor.execute(kind,width,v,plant,np.zeros((1024,20),"f"),0,policy.older.score.start(v,plant))[0]
        base=motor.cost(zero,v,plant)
        if width==0:
            np.testing.assert_array_equal(natural["command"][j,i],zero[:,:,0])
            np.testing.assert_allclose(natural["cost"][j,i],base,rtol=0.,atol=1.e-9)
        measures=[]
        for mode,name in enumerate(BASIC):
            trace,bias,choice=run_one(tag,j,width,mode,v,plant,actors)
            if not pilot:
                expected=picks[:,mode-1] if mode else np.zeros(1024,int)
                np.testing.assert_array_equal(choice[:,0],expected)
            cost=motor.cost(trace,v,plant)
            if width==0 and mode in (2,3):
                before=anchor if mode==2 else other
                np.testing.assert_array_equal(before["command"][j,i],trace[:,:,0])
                np.testing.assert_array_equal(before["proposal"][j,i],choice)
                np.testing.assert_allclose(before["cost"][j,i],cost,atol=1.e-9,rtol=0.)
            delta=cost-base
            delta[:,0]*=-1.
            altered=abs(trace[:,:,0]-zero[:,:,0])>1.e-7
            first=np.where(altered.any(1),altered.argmax(1),-1)
            assert not altered[:,0].any()
            measures.append(dict(change=delta,first=first,choice=choice,initial=bias[:,:5],
                     peak=trace[:,:,9].argmax(1),command=trace[:,:,0]))
        rows.append({q:np.stack([a[q]for a in measures])for q in measures[0]})
        print(tag,kind,width,i,flush=True)
    result={q:np.stack([a[q]for a in rows])for q in rows[0]}
    if pilot:
        write(R/"ramp_loop_pilot.json",dict(source=source(),num=1024,program=kind,
              steps=len(rows),methods=BASIC,same=True,label=tag))
    else:
        f,r=files(tag,j,width)
        save(f,**result)
        write(r,dict(choices=sha(LOCK),source=source(),tag=tag,program=kind,width=width,data=sha(f)))


def verify(tag,j,width):
    f,r=files(tag,j,width)
    assert read(r)==dict(choices=sha(LOCK),source=source(),tag=tag,program=KINDS[j],width=width,data=sha(f))
    return load(f)


def finish():
    documents={}
    for k in TAGS:
        latent=original.data(k,True)
        for j,kind in enumerate(KINDS):
            prior=verify(k,j,0)
            when=latent["z"][j,:,16]-160
            compare=np.arange(20)[None,:]<=when[:,None]
            for width in WIDTH:
                x=verify(k,j,width)
                np.testing.assert_array_equal(x["choice"][...,0],prior["choice"][...,0])
                for n in range(REPS):
                    for m in range(4):
                        np.testing.assert_array_equal(x["command"][n,m][compare],prior["command"][n,m][compare])
                r=files(k,j,width)[1]
                documents[r.name]=sha(r)
    write(FINAL,dict(records=documents,source=source(),proposal=sha(LOCK),
             executed=len(documents)*REPS*1024*5))
    print(len(documents),len(documents)*REPS*1024*5,flush=True)


def graph():
    for tag in TAGS:
        yield job(tag,["ramp_run39.py","propose",tag],first_files(tag),pool="gpu",sources=STATIC,
                 inputs=[gate.GATE,old.SELECTION,PROOF,HISTORY])
    yield job("pre",["ramp_run39.py","seal"],[LOCK],deps=TAGS,sources=STATIC,inputs=[PROOF])
    records=[]
    for tag in TAGS:
        for j in range(4):
            for width in WIDTH:
                key=f"{tag}_{j}_{width}"
                records.append(key)
                yield job(key,["ramp_run39.py","roll",tag,j,width],files(tag,j,width),deps=["pre"],
                      pool="gpu",sources=STATIC,inputs=[HISTORY,PROOF,R/"ramp_loop_pilot.json"])
    yield job("final",["ramp_run39.py","final"],[FINAL],deps=records,sources=STATIC,inputs=[HISTORY])


if __name__=="__main__":
    action=sys.argv[1]
    if action=="queue":
        run("ramp",graph(),dict(cpu=2,gpu=4),reserve=19800,check="--check"in sys.argv)
    elif action=="pilot":
        roll("loop6",3,0,True)
    elif action=="propose":
        propose(sys.argv[2])
    elif action=="roll":
        roll(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:
        {"seal":seal,"final":finish}[action]()
