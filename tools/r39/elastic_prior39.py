"""Stateful counterfactual preview. Three classes through the prefix, five only after possible engagement."""
from base39 import *
from jobs39 import job,run
import torch as t
import elastic_data39 as data
import elastic_step39 as dyn
import prepare_predict39 as motor
from prepare_predict39 import tensor,setup,anchor,core,trained
from elastic_data39 import d,plant,ROOT,R,LEARN,TRAIN,CAL,TEST,PILOT,u
from elastic_plant39 import laws37

TAGS=(*TRAIN,*CAL,*LEARN,*TEST)
WAYS=("arrival","static")
STATIC=[Path(v.__file__)for v in (data,dyn,motor,anchor,core,trained,plant,laws37)]
LOCK=ROOT/"prior/frozen.json"
CHECK=R/"elastic_predict_pilot.json"


def source():
    return {**data.source(),**motor.source(),**signed(__file__,*STATIC)}


def files(k,mode):
    f=ROOT/"prior"/(k+"_"+mode+".npz")
    return f,f.with_suffix(".json")


def constitutive(z,k):
    z=z.clone()
    z[...,23]=k
    z[...,31]=.01*t.sqrt(k)
    return z


def begin(actor,x):
    z,h=actor.infer(x)[:2]
    z=z.clone()
    z[...,23]=z[...,31]=0.
    assert t.equal(z[:,0],z[:,1]) and t.equal(h[:,0],h[:,1])
    return z[:,0].contiguous(),h[:,0].contiguous()


def prepare(actor,start,memo,prev,seen,commands,mode,actual=None):
    n,p=commands.shape[:2]
    assert commands.shape==(n,p,8)
    assert start.shape==(n,32) and memo.shape==(n,112)
    z=constitutive(start[:,None,None].expand(n,p,3,32),start.new_tensor([*plant.STIFF,0.]))
    h=memo[:,None,None].expand(n,p,3,112).contiguous()
    prev=prev[:,None,None].expand(n,p,3)
    seen=seen[:,None,None].expand(n,p,3,3)
    if actual is not None:
        assert actual.shape==(n,p,8,3)
    trace=[]
    for k in range(8):
        command=commands[:,:,k,None].expand(n,p,3)
        z,h,point=dyn.frame(actor,z,h,prev,seen,command,mode)
        prev=command
        seen=((point[...,1:4]/actor.resolution).round()*actor.resolution
               if actual is None else actual[:,:,k,None,:].expand(n,p,3,3))
        trace.append(point)
    tape=t.stack(trace,3)
    assert t.equal(tape[...,0],commands[:,:,None].expand(n,p,3,8))
    assert not tape[:,:,2,:,11].any()
    return dict(head=tape,state=z,memory=h,seen=seen)


def attach(z,h,seen,tape):
    order=z.new_tensor(plant.CACHED,dtype=t.long)
    assert z.shape[-2:]==(3,32)
    z=constitutive(z.index_select(-2,order),z.new_tensor([*plant.STIFF,*plant.STIFF,0.]))
    return z,h.index_select(-2,order),seen.index_select(-2,order),tape.index_select(-3,order)


def forecast(actor,z,h,seen,tape,goals,offsets,mode):
    # Row, possible direction, mechanism, policy. Keep delayed and absent branches separate only now.
    n=len(z)
    assert z.shape==(n,5,32)and seen.shape==(n,5,3)and tape.shape==(n,5,8,12)
    assert goals.shape==(n,2,20)and offsets.shape==(n,2,17,20)
    x=z[:,None,:,None].expand(n,2,5,17,32)
    memory=h[:,None,:,None].expand(n,2,5,17,112).contiguous()
    y=seen[:,None,:,None].expand(n,2,5,17,3)
    previous=tape[:,None,:,-1:,0].expand(n,2,5,17)
    integral=t.zeros_like(previous)
    points=[]
    for j in range(20):
        cmd,integral=laws37.action(y,goals[:,:,None,None,j],integral,previous,actor.coeff[0],
                                  offsets[:,:,None,:,j])
        x,memory,next1=dyn.frame(actor,x,memory,previous,y,cmd,mode)
        y=(next1[...,1:4]/actor.resolution).round()*actor.resolution
        previous=cmd
        points.append(next1)
    future=t.stack(points,4)
    assert future.shape==(n,2,5,17,20,12)
    assert t.equal(future[:,:,:,:1,0].expand_as(future[:,:,:,:,0]),future[:,:,:,:,0])
    alltime=t.cat((tape[:,None,:,None].expand(n,2,5,17,8,12),future),4)
    ref=t.cat([goals.new_zeros(n,2,8),goals],2)
    price=core.metrics(alltime.reshape(n*2,5,17,28,12),ref.reshape(n*2,28)).reshape(n,2,5,17,9)
    tau=(alltime[...,11]-1.5*ref[:,:,None,None]).square().mean(-1).sqrt()
    total=t.hypot(price[...,0],200.*tau)
    cost=t.cat([price,tau[...,None],total[...,None]],-1)
    motion=t.cat([future[...,4:7],future[...,11:12]],-1)
    assert not motion[:,:,4,:,:,3].any()
    return dict(price=cost,motion=motion)


def predict_chunk(actor,x,v,mode,full=False,test=False):
    n=len(v["cmd"])
    a,b=begin(actor,x)
    commands=tensor(plant.PULSE)[None].expand(n,7,8)
    initial=prepare(actor,a,b,x[3],x[4],commands,mode)
    out=dict(now=x[0],start=a,memo=b,**initial)
    if test:
        reverse=prepare(actor,a,b,x[3],x[4],commands.flip(1),mode)
        for k,z in initial.items():
            assert t.equal(z,reverse[k].flip(1)),k
    if full:
        z,h,y,tape=attach(*(initial[q]for q in ("state","memory","seen","head")))
        for value in (h,y,tape,z[...,:8]):
            assert t.equal(value[:,:,2],value[:,:,3])and t.equal(value[:,:,2],value[:,:,4])
        args=[a.flatten(0,1)for a in (z,h,y,tape)]
        target=tensor(v["options"]).repeat_interleave(7,0)
        offsets=tensor(plant.schedule(v["options"],"large")).repeat_interleave(7,0)
        pred=forecast(actor,*args,target,offsets,mode)
        if test:
            alt=forecast(actor,*args,target.flip(1),offsets.flip(1),mode)
            for k,field in pred.items():
                assert t.equal(alt[k].flip(1),field),k
        out.update({k:u.reshape(n,7,*u.shape[1:])for k,u in pred.items()})
    return out


@t.inference_mode()
def predict(k,test=False):
    setup()
    v=data.get(k)
    fit=data.calibration(k)
    info=u.assign(k)[::2]
    results={m:{}for m in WAYS}
    for seed in SEEDS:
        who=np.flatnonzero(info==seed)
        actuator=motor.fetch("arrival",seed)
        init=anchor.base.fetch("joint",seed)
        for j in range(0,len(who),24):
            ix=who[j:j+24]
            cut=lambda a:{q:x[ix]for q,x in a.items()}
            view=cut(v)
            x=motor.context(init,cut(fit),view)
            for m,out in results.items():
                q=predict_chunk(actuator,x,view,m,k not in (*TRAIN,*CAL),test)
                for name,val in q.items():
                    a=val.cpu().numpy()
                    if name not in out:
                        out[name]=np.empty((len(info),*a.shape[1:]),a.dtype)
                    out[name][ix]=a
        print(k,seed,len(who),flush=True)
    for name in ("now","start","memo"):
        np.testing.assert_array_equal(results["arrival"][name],results["static"][name])
    receipts={}
    for m,q in results.items():
        a,r=files(k,m)
        save(a,**q)
        write(r,dict(source=source(),tag=k,way=m,inputs=sha(d.files(k)[0]),cal=sha(d.calibration(k)[1]),
              forecast=sha(a),models=sha(trained.LOCK)))
        receipts[m]=sha(r)
    if test:
        write(CHECK,dict(source=source(),pilot=receipts,prefixes=True,cues=True,late_equal=True,parents=len(info)))


def get(k,m="arrival"):
    a,r=files(k,m)
    if k!=PILOT:
        assert read(LOCK)["items"][r.name]==sha(r)
    v=read(r)
    assert v["source"]==source()and v["forecast"]==sha(a)and v["tag"]==k and v["way"]==m
    return load(a)


def seal():
    receipts={}
    for k in TAGS:
        for m in WAYS:
            a,r=files(k,m)
            v=read(r)
            assert v==dict(source=source(),tag=k,way=m,inputs=sha(d.files(k)[0]),cal=sha(d.calibration(k)[1]),
                forecast=sha(a),models=sha(trained.LOCK))
            receipts[r.name]=sha(r)
    write(LOCK,dict(source=source(),items=receipts,roots=sha(data.LOCK)))


def graph():
    for k in TAGS:
        yield job(k,["elastic_prior39.py","predict",k],[f for m in WAYS for f in files(k,m)],pool="gpu",
             sources=STATIC,inputs=[CHECK,dyn.MATH,trained.LOCK,data.LOCK,d.files(k)[2]])
    yield job("seal",["elastic_prior39.py","seal"],[LOCK],deps=TAGS,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("elasticprior",graph(),dict(cpu=1,gpu=3),reserve=27000,check="--check"in sys.argv)
    elif cmd=="pilot":
        predict(PILOT,True)
    elif cmd=="predict":
        predict(sys.argv[2])
    else:
        assert cmd=="seal"
        seal()
