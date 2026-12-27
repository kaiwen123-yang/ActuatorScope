"""One pair of recurrent physical states across all preparation actions and possible future task signs."""
from base39 import *
import torch as t
import prepare_data39 as d
import arrival39 as arrival
import arrival_train39 as trained
import branch39 as original
import branch_train39 as prior
import alias_features39 as anchor
import joint39 as core
from latent_predict38 import setup,tensor
from prepare_data39 import TAGS,PILOT,TRAIN,CAL,TEST,ROOT,R,KINDS,SPEC,u,ACTIONS
from alias_labels39 import menu
from jobs39 import job,run

VARIANTS=("arrival","before","static")
FOCAL=VARIANTS[0]
LOADS=(.0059,.01725)
CHECK=R/"prepare_forecast_pilot.json"
LOCK=ROOT/"forecast/frozen.json"
STATIC=[Path(q.__file__)for q in (arrival,trained,prior,original,anchor,core,d)]


def source():
    return {**trained.source(),**d.source(),**signed(__file__,*STATIC)}


def fetch(m,s):
    if m=="static":
        assert read(prior.LOCK)["weights"][f"{m}_{s}"]==sha(original.files(m,s)[2])
        return original.fetch(m,s)
    assert read(trained.LOCK)["weights"][f"{m}_{s}"]==sha(arrival.files(m,s)[2])
    return arrival.fetch(m,s)


def files(k,m):
    p=ROOT/"forecast"/(k+"_"+m+".npz")
    return p,p.with_suffix(".json")


def begin(x,actor,order):
    state=actor.infer(x)
    z,h=state[:2]
    branch=z.clone()
    assert z.shape[1:]==(2,32)and h.shape[1:]==(2,112)
    # This is a prior over a payload, not a truth-channel update. The load labels are not arguments.
    branch[...,8]=z.new_tensor(order)
    branch[...,23]=0.
    branch[...,31]=0.
    assert t.equal(branch[:,0,:8],branch[:,1,:8])
    assert t.equal(h[:,0],h[:,1])
    return branch,h


def launch(x,actor,commands,order):
    z,h=begin(x,actor,order)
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


def response(actor,received,goals):
    z,h,previous,obs=received
    n,L=z.shape[:2]
    def broadcast(v):
        v=v[:,:,None].expand(n,L,2,2,*v.shape[3:])
        return v.reshape(n*L*4,*v.shape[4:])
    x,y,b,c=map(broadcast,received)
    possible=goals[:,None,:,None].expand(n,L,2,2,20).reshape(n*L*4,20)
    actions=tensor(menu())[None].expand(len(x),-1,-1)
    later=actor.simulate((x[:,None],y[:,None]),b,c,possible,actions)[:,:,0]
    later=later.reshape(n,L,2,2,17,20,11)
    assert t.equal(later[:,:,:,:,0],later[:,:,:,:,1])
    assert t.equal(later[:,:,:,:,:1,0].expand_as(later[:,:,:,:,:,0]),later[:,:,:,:,:,0])
    return later


def compute(actor,x,goals,commands,order=LOADS):
    head,end=launch(x,actor,commands,order)
    later=response(actor,end,goals)
    # Arrays are parent, prefix, task direction, load hypothesis, suffix, time, channel.
    n=len(goals)
    assert goals.shape==(n,2,20)
    aligned=head[:,:,None,:,None].expand(n,7,2,2,17,8,11)
    whole=t.cat((aligned,later),5)
    ref=t.cat([goals.new_zeros(n,2,8),goals],2)
    price=core.metrics(whole.permute(0,2,1,3,4,5,6).reshape(n*2,7,2,17,28,11),
                       ref.reshape(-1,28)).reshape(n,2,7,2,17,9).transpose(1,2)
    channel=whole[...,9]
    amplitude=channel.amax(-1)
    t.testing.assert_close(price[...,7],amplitude,atol=0.,rtol=0.)
    return dict(current=x[0],end=end[0][...,:8],head=head[...,1:7],
                final=later[...,4:7],cost=price,peak_time=channel.argmax(-1).float())


def context(backbone,cal,v):
    assert set(v)=={"cmd","packet","options"}
    assert set(cal)=={"fit_param","fit_score","fit_normalized","fit_residual"}
    neutral=np.zeros((len(v["cmd"]),20),"f")
    a=anchor.extract(backbone,cal,v["cmd"],v["packet"],neutral)
    return original.columns(a)


@t.inference_mode()
def prepare(k,check=False):
    setup()
    v=d.get(k)
    c=d.calibrated(k)
    ids=u.assign(k)[::2]
    outputs={m:{}for m in VARIANTS}
    probe=[]
    for s in SEEDS:
        who=np.flatnonzero(ids==s)
        nets={m:fetch(m,s)for m in VARIANTS}
        base=anchor.base.fetch("joint",s)
        for start in range(0,len(who),48):
            ix=who[start:start+48]
            cut=lambda obj:{key:val[ix]for key,val in obj.items()}
            x=context(base,cut(c),cut(v))
            commands=tensor(ACTIONS)[None].expand(len(ix),7,8)
            goals=tensor(v["options"][ix])
            for m,net in nets.items():
                trial=compute(net,x,goals,commands)
                if check:
                    # Permute future task signs. Preparation states are not given the future cue.
                    alt=compute(net,x,goals.flip(1),commands)
                    for col in trial:
                        got=alt[col] if col in ("current","head","end")else alt[col].flip(2)
                        assert t.equal(trial[col],got),col
                    flip=compute(net,x,goals,commands,LOADS[::-1])
                    for col in trial:
                        if col!="current":
                            assert t.equal(trial[col],flip[col].flip(2 if col in ("head","end")else 3)),col
                    alt=compute(net,x,goals,commands.flip(1))
                    for col in trial:
                        if col!="current":
                            assert t.equal(trial[col],alt[col].flip(1)),col
                    probe.append([m,s,len(ix)])
                for field,val in trial.items():
                    array=val.cpu().numpy()
                    if field not in outputs[m]:
                        outputs[m][field]=np.empty((len(ids),*array.shape[1:]),array.dtype)
                    outputs[m][field][ix]=array
        print(k,s,len(who),flush=True)
    for m in VARIANTS:
        pack=outputs[m]
        assert pack["cost"].shape==(len(ids),7,2,2,17,9)
        for col,y in pack.items():
            assert np.isfinite(y).all(),col
        f,r=files(k,m)
        save(f,**pack)
        write(r,dict(tag=k,source=source(),initial=sha(d.files(k)[0]),calibration=sha(d.calibration(k)[1]),
            forecast=sha(f),trained=sha(trained.LOCK),old=sha(prior.LOCK),inputs=LOADS))
    if check:
        write(CHECK,dict(source=source(),orders=probe,goals=True,branches=True,prefixes=True,
                       receipts={m:sha(files(k,m)[1])for m in VARIANTS}))


def bind():
    registry={}
    for k in TAGS:
        for m in VARIANTS:
            a,r=files(k,m)
            info=read(r)
            assert info["source"]==source()and info["forecast"]==sha(a)
            assert info["trained"]==sha(trained.LOCK)and info["old"]==sha(prior.LOCK)
            assert info["initial"]==sha(d.files(k)[0])and info["calibration"]==sha(d.calibration(k)[1])
            registry[r.name]=sha(r)
    write(LOCK,dict(source=source(),items=registry,history=sha(d.LOCK)))
    print(len(registry),flush=True)


def get(k,m):
    f,r=files(k,m)
    if k!=PILOT:
        assert read(LOCK)["items"][r.name]==sha(r)
    info=read(r)
    assert info["source"]==source()and info["forecast"]==sha(f)
    return load(f)


def graph():
    for k in TAGS:
        yield job(k,["prepare_predict39.py","predict",k],[f for m in VARIANTS for f in files(k,m)],
                sources=STATIC,pool="gpu",inputs=[CHECK,d.LOCK,trained.LOCK,prior.LOCK,d.files(k)[-1]])
    yield job("seal",["prepare_predict39.py","seal"],[LOCK],deps=TAGS,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("prepareforecast",graph(),dict(cpu=1,gpu=3),reserve=21000,check="--check"in sys.argv)
    elif cmd=="pilot":
        prepare(PILOT,True)
    elif cmd=="predict":
        prepare(sys.argv[2])
    else:
        assert cmd=="seal"
        bind()
