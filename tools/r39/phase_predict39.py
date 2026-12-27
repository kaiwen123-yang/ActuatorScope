"""Simulate a bank of feedback responses without the realized goal, plant law, or outcomes."""
from base39 import *
from jobs39 import job,run
import torch as t
import phase_data39 as data
from phase_data39 import d,model,ROOT,R,ROUTES,TEST,TRAIN,CAL,PILOT,u
from prepare_predict39 import core,anchor,prior,trained,setup,tensor,LOADS

STATIC=[Path(data.__file__),*data.STATIC,*model.STATIC]
DELAY=(2.,17.)
LOCK=ROOT/"flow/lock.json"
CHECK=R/"phase_predict_pilot.json"
TAGS=(*TRAIN,*CAL,*TEST)


def source():
    return {**data.source(),**model.source(),**signed(__file__,*STATIC)}


def files(k,name,m):
    a=ROOT/"flow"/f"{k}_{name}_{m}.npz"
    return a,a.with_suffix(".json")


def start(actor,x,commands,name,reverse):
    z,h=actor.infer(x)[:2]
    z=z.clone()
    z[...,23]=z[...,31]=0.
    assert t.equal(z[:,0],z[:,1])and t.equal(h[:,0],h[:,1])
    values=DELAY if name=="delay" else LOADS
    z[...,14 if name=="delay"else 8]=z.new_tensor(values[::-1] if reverse else values)
    n,L=commands.shape[:2]
    assert L==7 and commands.shape[-1]==8
    prev=x[3][:,None,None].expand(n,L,2)
    seen=x[4][:,None,None].expand(n,L,2,3)
    z=z[:,None].expand(n,L,2,32)
    h=h[:,None].expand(n,L,2,112).contiguous()
    past=[]
    for j in range(8):
        current=commands[:,:,j,None].expand(n,L,2)
        z,h,raw=actor.frame(z,h,prev,seen,current)
        prev=current
        seen=(raw[...,1:4]/actor.resolution).round()*actor.resolution
        past.append(raw)
    trace=t.stack(past,3)
    assert t.equal(trace[...,0],commands[:,:,None].expand(n,L,2,8))
    assert t.equal(trace[:,:,:,:1],trace[:,:1,:,:1].expand_as(trace[:,:,:,:1]))
    return trace,(z,h,prev,seen)


def compute(actor,x,goal,name,flip=False,permute=False):
    n=len(goal)
    assert goal.shape==(n,2,20)
    commands=tensor(data.pulse(name))[None].expand(n,7,8)
    if permute:
        commands=commands.flip(1)
    head,end=start(actor,x,commands,name,flip)
    def broadcast(v):
        v=v[:,:,None].expand(n,7,2,2,*v.shape[3:])
        return v.reshape(n*28,*v.shape[4:])
    z,h,prev,seen=map(broadcast,end)
    targets=tensor(goal.copy())
    possible=targets[:,None,:,None].expand(n,7,2,2,20).reshape(n*28,20)
    actions=tensor(data.candidate(goal,name).copy())[:,None,:,None].expand(n,7,2,2,17,20).reshape(n*28,17,20)
    later=actor.simulate((z[:,None],h[:,None]),prev,seen,possible,actions)[:,:,0]
    later=later.reshape(n,7,2,2,17,20,11)
    assert t.equal(later[:,:,:,:,:1,0].expand_as(later[:,:,:,:,:,0]),later[:,:,:,:,:,0])
    if name=="local":
        assert t.equal(later[:,:,:,:,0],later[:,:,:,:,1])
    aligned=head[:,:,None,:,None].expand(n,7,2,2,17,8,11)
    whole=t.cat((aligned,later),5)
    ref=t.cat([targets.new_zeros(n,2,8),targets],2)
    price=core.metrics(whole.permute(0,2,1,3,4,5,6).reshape(n*2,7,2,17,28,11),
                       ref.reshape(-1,28)).reshape(n,2,7,2,17,9).transpose(1,2)
    channel=whole[...,9]
    t.testing.assert_close(price[...,7],channel.amax(-1),atol=0.,rtol=0.)
    return dict(current=x[0],end=end[0][...,:8],head=head[...,1:7],
                final=later[...,4:7],cost=price,peak_time=channel.argmax(-1).float())


def tests(actor,x,g,name,trial):
    # Same root data. Switch each future choice axis in isolation.
    alt=compute(actor,x,g[:,::-1],name)
    for col,q in trial.items():
        assert t.equal(q,alt[col] if col in ("current","head","end")else alt[col].flip(2)),col
    alt=compute(actor,x,g,name,flip=True)
    for col,q in trial.items():
        if col!="current":
            assert t.equal(q,alt[col].flip(2 if col in ("head","end")else 3)),col
    alt=compute(actor,x,g,name,permute=True)
    for col,q in trial.items():
        if col!="current":
            assert t.equal(q,alt[col].flip(1)),col
    if name=="local":
        legacy=model.compute(actor,x,tensor(g),tensor(data.pulse(name))[None].expand(len(g),7,8))
        for col,q in trial.items():
            assert t.equal(q,legacy[col]),col


@t.inference_mode()
def predict(k,check=False):
    setup()
    v=data.get(k)
    c=data.calibration(k)
    ids=u.assign(k)[::2]
    outputs={r:{}for r in ROUTES}
    probe=[]
    for s in SEEDS:
        who=np.flatnonzero(ids==s)
        nets={m:model.fetch(m,s)for m in model.VARIANTS}
        base=anchor.base.fetch("joint",s)
        for a in range(0,len(who),48):
            ix=who[a:a+48]
            cut=lambda obj:{key:val[ix]for key,val in obj.items()}
            x=model.context(base,cut(c),cut(v))
            goals=v["options"][ix]
            for (name,m),pack in outputs.items():
                trial=compute(nets[m],x,goals,name)
                if check:
                    tests(nets[m],x,goals,name,trial)
                    probe.append([name,m,s,len(ix)])
                for field,val in trial.items():
                    array=val.cpu().numpy()
                    if field not in pack:
                        pack[field]=np.empty((len(ids),*array.shape[1:]),array.dtype)
                    pack[field][ix]=array
        print(k,s,len(who),flush=True)
    for name,m in ROUTES:
        pack=outputs[name,m]
        assert pack["cost"].shape==(len(ids),7,2,2,17,9)
        for col,y in pack.items():
            assert np.isfinite(y).all(),col
        f,r=files(k,name,m)
        save(f,**pack)
        write(r,dict(tag=k,case=name,way=m,source=source(),initial=sha(d.files(k)[0]),
            calibration=sha(d.calibration(k)[1]),forecast=sha(f),trained=sha(trained.LOCK),
            old=sha(prior.LOCK),inputs=DELAY if name=="delay"else LOADS))
    for col in ("head","end","current"):
        np.testing.assert_array_equal(outputs["lead","arrival"][col],outputs["local","arrival"][col])
    if check:
        write(CHECK,dict(source=source(),orders=probe,goals=True,branches=True,prefixes=True,
            local_legacy_equal=True,receipts={name+"_"+m:sha(files(k,name,m)[1])for name,m in ROUTES}))


def seal():
    registry={}
    for k in TAGS:
        for name,m in ROUTES:
            a,r=files(k,name,m)
            obj=read(r)
            assert obj["source"]==source() and obj["forecast"]==sha(a)
            assert obj["trained"]==sha(trained.LOCK) and obj["old"]==sha(prior.LOCK)
            assert obj["initial"]==sha(d.files(k)[0]) and obj["calibration"]==sha(d.calibration(k)[1])
            assert [obj["tag"],obj["case"],obj["way"]]==[k,name,m]
            registry[r.name]=sha(r)
    write(LOCK,dict(source=source(),items=registry,history=sha(data.HEAD),learning=sha(d.LOCK)))


def get(k,name,m):
    a,r=files(k,name,m)
    if k!=PILOT:
        assert read(LOCK)["items"][r.name]==sha(r)
    rec=read(r)
    assert rec["source"]==source() and rec["forecast"]==sha(a)
    return load(a)


def graph():
    for k in TAGS:
        yield job(k,["phase_predict39.py","predict",k],[p for n,m in ROUTES for p in files(k,n,m)],
           sources=STATIC,pool="gpu",inputs=[CHECK,d.LOCK,data.HEAD,trained.LOCK,prior.LOCK,d.files(k)[-1]])
    yield job("seal",["phase_predict39.py","seal"],[LOCK],deps=TAGS,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("phasepred",graph(),dict(cpu=1,gpu=4),reserve=23500,check="--check"in sys.argv)
    elif cmd=="pilot":
        predict(PILOT,True)
    elif cmd=="predict":
        predict(sys.argv[2])
    else:
        assert cmd=="seal"
        seal()
