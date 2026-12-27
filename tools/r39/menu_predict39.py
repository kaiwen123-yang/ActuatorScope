"""Same starting state, same actuator, and a separately evolving virtual sensor for every feedback choice."""
from base39 import *
from jobs39 import job,run
import menu_data39 as data
import phase_predict39 as old
import torch as t
from phase_predict39 import model,anchor,core,tensor,setup,trained,LOADS
from menu_data39 import ROOT,R,TRAIN,TEST,PILOT,d,u,LIBRARIES,plant,pool
from feedback_plant39 import laws37

WORK=ROOT/"preview"
WORK.mkdir(exist_ok=True)
MODES=(*LIBRARIES,"static")
CHECK=R/"motion_predict_pilot.json"
LOCK=WORK/"frozen.json"
STATIC=[Path(a.__file__)for a in (data,old,anchor,core,model,pool,plant,laws37)]
TAGS=(*TRAIN,*TEST)


def source():
    return {**old.source(),**data.source(),**signed(__file__,*STATIC)}


class Fixed:
    def __init__(self,actor):
        self.infer=actor.infer
        self.coeff=actor.coeff
        self.resolution=actor.resolution

    def frame(self,z,h,prev,seen,cmd):
        out=model.original.flow.step(z,prev,cmd)
        return t.cat([out[...,11:],z[...,8:]],-1),h,out[...,:11]


def values(actor,state,targets,offsets,coeff):
    z,h,prev,seen=state
    n=len(z)
    assert z.shape[1:]==(7,2,32) and offsets.shape==(n,2,17,20)
    def repeat(x):
        return x[:,:,None,:,None].expand(n,7,2,2,17,*x.shape[3:])
    z,h,prev,seen=(repeat(x)for x in (z,h,prev,seen))
    h=h.contiguous()
    memory=t.zeros_like(prev)
    records=[]
    j,k,l=coeff.unbind(-1)
    for tick in range(20):
        goal=targets[:,None,:,None,None,tick]
        off=offsets[:,None,:,None,:,tick]
        a,v,current=seen.unbind(-1)
        extra=off+j*(goal-a)-k*v-l*current
        delta=t.zeros_like(prev)if tick==0 else extra.clamp(-.012,.012)
        cmd,memory=laws37.action(seen,goal,memory,prev,actor.coeff[0],delta)
        z,h,raw=actor.frame(z,h,prev,seen,cmd)
        seen=(raw[...,1:4]/actor.resolution).round()*actor.resolution
        prev=cmd
        records.append(raw)
    trace=t.stack(records,5)
    assert t.equal(trace[:,:,:,:,:1,0].expand_as(trace[:,:,:,:,:,0]),trace[:,:,:,:,:,0])
    return trace


def run_bank(actor,state,head,current,goal,offset,gain):
    n=len(goal)
    rest=values(actor,state,goal,offset,gain)
    path=t.cat((head[:,:,None,:,None].expand(n,7,2,2,17,8,11),rest),5)
    ref=t.cat([goal.new_zeros(n,2,8),goal],2)
    cost=core.metrics(path.permute(0,2,1,3,4,5,6).reshape(n*2,7,2,17,28,11),
             ref.reshape(-1,28)).reshape(n,2,7,2,17,9).transpose(1,2)
    t.testing.assert_close(cost[...,7],path[...,9].amax(-1),rtol=0.,atol=0.)
    return dict(current=current,end=state[0][...,:8],head=head[...,1:7],final=rest[...,4:7],
                cost=cost,peak_time=path[...,9].argmax(-1).float())


def files(k,name):
    f=WORK/(k+"_"+name+".npz")
    return f,f.with_suffix(".json")


@t.inference_mode()
def simulate(k,pilot=False):
    setup()
    v=data.get(k)
    fit=data.calibration(k)
    ids=u.assign(k)[::2]
    n=len(ids)
    offsets={m:data.menu(v["options"],m)for m in LIBRARIES}
    offsets["static"]=offsets["balanced"]
    results={m:{}for m in MODES}
    gaps=[]
    for s in SEEDS:
        who=np.flatnonzero(ids==s)
        joint=anchor.base.fetch("joint",s)
        actor=model.fetch("arrival",s)
        fixed=Fixed(actor)
        for i in range(0,len(who),48):
            ix=who[i:i+48]
            cut=lambda obj:{j:a[ix]for j,a in obj.items()}
            x=model.context(joint,cut(fit),cut(v))
            goal=tensor(v["options"][ix])
            commands=tensor(plant.pulse("original"))[None].expand(len(ix),7,8)
            heads={name:model.launch(actor=net,x=x,commands=commands,order=LOADS)for name,net in (("arrival",actor),("static",fixed))}
            for m in MODES:
                net=fixed if m=="static"else actor
                head,end=heads["static"if m=="static"else"arrival"]
                off=tensor(offsets[m][0][ix])
                gain=tensor(offsets[m][1])
                result=run_bank(net,end,head,x[0],goal,off,gain)
                if pilot:
                    # Swap the cue order and permute the feedback choices, preserving the nominal first action.
                    alt=run_bank(net,end,head,x[0],goal.flip(1),off.flip([1,2]),gain.flip(0))
                    for name,arr in result.items():
                        compare=alt[name]if name in ("current","head","end")else alt[name].flip([2,4])
                        assert t.equal(arr,compare),name
                    if m=="original":
                        prior=old.compute(actor,x,v["options"][ix],"lead")
                        for name,arr in result.items():
                            gap=float(abs(arr-prior[name]).max())
                            gaps.append(gap)
                            assert gap<1.e-5,(name,gap)
                for name,arr in result.items():
                    a=arr.cpu().numpy()
                    if name=="final"and k in TRAIN:
                        # Preserve the exact three summaries used by value features, not whole training paths.
                        a=np.concatenate([a[...,0,:],a[...,-1,:],a.mean(5)],-1)
                        name="forecast"
                    if name not in results[m]:
                        results[m][name]=np.empty((n,*a.shape[1:]),a.dtype)
                    results[m][name][ix]=a
        print(k,s,len(who),flush=True)
    for name in ("head","current","end"):
        for m in LIBRARIES:
            np.testing.assert_array_equal(results[m][name],results["balanced"][name])
    for m,pack in results.items():
        f,r=files(k,m)
        save(f,**pack)
        write(r,dict(source=source(),tag=k,mode=m,model=sha(trained.LOCK),menu=sha(pool.PICK),
              initial=sha(d.files(k)[0]),cal=sha(d.calibration(k)[-1]),forecast=sha(f)))
    if pilot:
        write(CHECK,dict(source=source(),parents=n,orders=True,legacy=max(gaps),trials=len(gaps)))
        print(max(gaps),flush=True)


def get(k,m):
    f,r=files(k,m)
    if k!=PILOT:
        assert read(LOCK)["items"][r.name]==sha(r)
    assert read(r)["source"]==source()and read(r)["forecast"]==sha(f)
    return load(f)


def seal():
    meta={}
    for k in TAGS:
        for m in MODES:
            f,r=files(k,m)
            assert read(r)==dict(source=source(),tag=k,mode=m,model=sha(trained.LOCK),menu=sha(pool.PICK),
              initial=sha(d.files(k)[0]),cal=sha(d.calibration(k)[-1]),forecast=sha(f))
            meta[r.name]=sha(r)
    write(LOCK,dict(source=source(),items=meta,roots=sha(data.LOCK)))


def graph():
    for k in TAGS:
        yield job(k,["menu_predict39.py","predict",k],[q for m in MODES for q in files(k,m)],pool="gpu",
              inputs=[data.LOCK,pool.PICK,trained.LOCK,d.files(k)[2],CHECK],sources=STATIC)
    yield job("seal",["menu_predict39.py","seal"],[LOCK],deps=TAGS,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("motionpred",graph(),dict(cpu=1,gpu=3),reserve=26000,check="--check"in sys.argv)
    elif cmd=="pilot":
        simulate(PILOT,True)
    elif cmd=="predict":
        simulate(sys.argv[2])
    else:
        assert cmd=="seal"
        seal()
