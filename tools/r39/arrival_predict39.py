"""Blind per-parent forecasts. Every control path uses its own full measurement history."""
from base39 import *
import torch as t
import arrival_data39 as d
import arrival39 as arrival
import arrival_train39 as train
import branch_predict39 as prev
from branch_predict39 import tensor,flatten,fit,legacy,old,align,net
from arrival_data39 import ROOT,CUTS,KEY,ROLE,CASE,SETS,FAMILIES,u,TAGS,PHASE
from jobs39 import job,run

NEW=arrival.MODES
OLD=("inside","outside","static","gru","pair","aligned","original")
OPTIONS=(*NEW,*OLD)
assert len(OPTIONS)==len(set(OPTIONS))==15
STAGES=("fit","tune","review","exam")
PILOT=SETS[d.PILOT][0]
BASE=ROOT/"forecast"
BASE.mkdir(exist_ok=True)
PILOTFILE=ROOT/"report/arrival_forecast_pilot.json"
SOURCES=[Path(q.__file__)for q in (d,arrival,train,prev,net,fit,old,align,legacy)]
MATRIX={k:tuple(tag for tag in TAGS if ROLE[tag]==k)for k in STAGES}


def source():
    return {**train.source(),**prev.source(),**d.source(),**signed(__file__,*SOURCES)}


def paths(tag,m):
    assert m in OPTIONS and tag in TAGS
    p=BASE/f"{tag}_{m}.npz"
    return p,p.with_suffix(".json")


def seal(stage):
    return BASE/(stage+"_locked.json")


def get_model(m,seed,trial=False):
    if m not in NEW:
        return prev.get_model(m,seed)
    if trial:
        t.manual_seed(seed)
        return arrival.Branch(m).cuda().eval()
    assert read(train.LOCK)["weights"][f"{m}_{seed}"]==sha(arrival.files(m,seed)[2])
    return arrival.fetch(m,seed)


def summaries(seq,goal,mass):
    # Command-dependent peaks can be equal because the peak lies in the shared
    # prefix. Keep the signed post-split slack, including both clock resolutions.
    prices=old.base.metrics(seq,goal)
    changes=prices-prices[:,:1]
    changes[...,0]*=-1.
    active=(seq[...,0]!=seq[:,:1,:,:,0]).int().cumsum(-1)>0
    raw=old.base.contrasts(seq)
    ceiling=raw[:,:1].amax(-2)
    latest=raw.masked_fill(~active[...,None],0.).amax(-2)
    slack=latest-ceiling
    order=raw.argmax(-2).float()/19.
    pop=active.any(-1)
    when=t.where(pop,active.int().argmax(-1)/20.,1.)
    context=t.cat((changes,slack,order,when[...,None]),-1)
    weight=mass[:,None,:,None]
    center=(context*weight).sum(2)
    # For a mixture, spread is about the conditional effects, not the raw pose.
    spread=(((context-center[:,:,None]).square()*weight).sum(2)).sqrt()
    return t.cat([center,spread],-1)


def forecast(actor,m,x,tape,actions):
    z=x[0]
    if m in NEW or m in net.METHODS:
        state,seq,point,cost,delta=actor(x,tape,actions)
        coords,h,w,p,logits,rho,fast=state
    elif m=="pair":
        p,logits,rho,fast,w,seq,point,cost,delta=actor(x,actions)
    elif m=="aligned":
        p,logits,rho,fast,feat=actor.revise(x)
        values=align.run(actor,(z,feat,x[3],x[4],x[5]),actions,"actual")[0]
        w=t.ones_like(p[:,:1])
        seq=values[:,:,None]
        cost,delta=old.point_cost(seq,x[5],w)
    else:
        assert m=="original"
        vals,cost,delta=old.frozen(x,actions)
        w=t.ones_like(x[3][:,None])
        seq=vals[:,:,None]
        fast=z[:,:8]
    assert t.isfinite(seq).all()and t.equal(seq[:,0],seq[:,1])
    assert t.equal(seq[:,:1,:,0].expand(-1,17,-1,-1),seq[:,:,:,0])
    picked,ok=legacy.select(delta)
    # Match the earlier Z implementation, with extra outputs used only by later C.
    out=dict(motion=seq[...,4:7],weights=w,expected=cost,eligible=ok,picked=picked,q=fast[:,2],
         external=z[:,23]if m=="original"else p[:,0]*rho,coordinates=fast,support=summaries(seq,x[5],w))
    if m!="original":
        out.update(prob=p[:,0],amplitude=rho)
    return out


def view(tag):
    v=d.get(tag)
    assert set(v)=={"cmd","packet","ref"}
    data=d.features(tag)
    assert set(data)==set(net.PS)
    a=tuple(flatten(z)for z in net.columns(data))
    history=fit.tape(v)
    ids=u.assign(KEY[tag])
    assert len(history)==3*len(ids)
    np.testing.assert_array_equal(ids[::2],ids[1::2])
    same=np.stack([(v["packet"][::2,arm,:t]==v["packet"][1::2,arm,:t]).all((1,2))&
                   (v["cmd"][::2,arm,:t]==v["cmd"][1::2,arm,:t]).all(1)for arm,t in CUTS])
    return a,history,ids,same


@t.inference_mode()
def compute(tag,m,actors,inspect=False):
    values,tape,ids,same=view(tag)
    menu=tensor(legacy.labels.menu())
    n=len(ids)
    gathered={}
    for s,actor in actors.items():
        grouped=np.flatnonzero(ids[::2]==s)
        indices=np.arange(n*3).reshape(-1,6)[grouped].reshape(-1)
        for j in range(0,len(indices),576):
            addr=indices[j:j+576]
            x=tuple(tensor(v[addr])for v in values)
            history=tensor(tape[addr])
            actions=menu[None].expand(len(history),-1,-1).contiguous()
            out=forecast(actor,m,x,history,actions)
            if inspect:
                ref=prev.forward(actor,"inside"if m in NEW else m,x,history,actions)
                for key,q in ref.items():
                    assert t.equal(out[key],q),key
                different=forecast(actor,m,x,-history,actions)
                for key in out:
                    assert t.equal(net.take(out[key],True),net.take(different[key],True)),key
                if m in NEW:
                    state=actor.stacked(x,history)
                    fixed=actor.simulate(state,x[3],x[4],x[5],actions)
                    again=actor.simulate(state,x[3],x[4],x[5],actions,fixed=fixed[...,0])
                    assert t.equal(fixed,again)
                    assert t.equal(fixed,actor.simulate(state,x[3],x[4],x[5],actions.flip(1)).flip(1))
            for key,v in out.items():
                val=v.cpu().numpy()
                if key not in gathered:
                    gathered[key]=np.empty((3*n,*val.shape[1:]),dtype=val.dtype)
                gathered[key][addr]=val
    assert set(actors)==set(SEEDS)
    out={k:legacy.rearrange(v)for k,v in gathered.items()}
    for k,q in out.items():
        np.testing.assert_array_equal(q[:,::2][same],q[:,1::2][same],err_msg=k)
    # Compress identical observations only after comparing all prediction fields.
    keep=np.ones((3,n),bool)
    keep[:,1::2]=~same
    inverse=np.cumsum(keep.ravel())-1
    packed=dict(inverse=inverse.reshape(keep.shape).astype("i"),**{k:y[keep]for k,y in out.items()})
    result=expand(packed)
    for k,q in result.items():
        np.testing.assert_array_equal(q,out[k],err_msg=k)
    return packed,int(same.sum())


def expand(x):
    return {k:a[x["inverse"]]for k,a in x.items()if k!="inverse"}


def marks():
    return dict(input=sha(d.FEATURES),fresh=sha(train.LOCK),legacy=sha(fit.LOCK),prospect=sha(prev.LOCK))


def evaluate(m,tags):
    prev.setup()
    actors={s:get_model(m,s)for s in SEEDS}
    version=source()
    ledger=marks()
    for tag in tags:
        packed,repeated=compute(tag,m,actors)
        f,r=paths(tag,m)
        save(f,**packed)
        write(r,dict(mode=m,tag=tag,source=version,ledger=ledger,repeated=repeated,data=sha(f)))
        print(m,tag,repeated,f.stat().st_size,flush=True)
    assert source()==version and ledger==marks()


def pilot():
    prev.setup()
    result={}
    for m in OPTIONS:
        actors={s:get_model(m,s,True)for s in SEEDS}
        x,n=compute(PILOT,m,actors,True)
        y=expand(x)
        assert n>0 and y["motion"].shape[:3]==(3,128,17)and y["support"].shape==(3,128,17,36)
        result[m]=dict(same=n,worlds=y["motion"].shape[3],counts=int((y["picked"]!=0).sum()))
        print(m,result[m],flush=True)
    write(PILOTFILE,dict(source=source(),scope=result,origin=sha(d.profiles(PILOT)[1]),
          note="untrained new observers for interface regression only"))


def freeze(stage):
    proofs={}
    for tag in MATRIX[stage]:
        counts=set()
        for m in OPTIONS:
            f,r=paths(tag,m)
            v=read(r)
            assert v["tag"]==tag and v["mode"]==m and v["data"]==sha(f)
            assert v["ledger"]==marks()and v["source"]==source()
            proofs[r.name]=sha(r)
            counts.add(v["repeated"])
        assert len(counts)==1
    write(seal(stage),dict(stage=stage,ledger=marks(),proofs=proofs,source=source()))
    print(stage,len(proofs),flush=True)


def read_one(tag,m):
    ref=read(seal(ROLE[tag]))
    f,r=paths(tag,m)
    assert ref["source"]==source() and ref["proofs"][r.name]==sha(r)
    assert sha(f)==read(r)["data"]
    return expand(load(f))


def graph(stage,testing=False):
    tags=MATRIX[stage]
    deps=[]
    base=[] if testing else [d.FEATURES,train.LOCK,prev.LOCK,fit.LOCK,PILOTFILE]
    for i in range(0,len(tags),4):
        part=tags[i:i+4]
        for m in OPTIONS:
            name=m+f"_{i//4:02d}"
            deps.append(name)
            yield job(name,["arrival_predict39.py","forecast",m,*part],
                [p for k in part for p in paths(k,m)],sources=SOURCES,inputs=base,pool="gpu")
    yield job("freeze",["arrival_predict39.py","seal",stage],[seal(stage)],deps=deps,sources=SOURCES,inputs=base)


def test():
    for stage in STAGES:
        g=dict(graph(stage,True))
        paths=[f for k in g for f in g[k]["outputs"]]
        assert len(paths)==len(set(paths))==len(MATRIX[stage])*30+1
        print(stage,len(g),len(paths),flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        name=sys.argv[2]
        assert read(PILOTFILE)["source"]==source()
        run("arrivalpred"+name,graph(name),dict(cpu=1,gpu=5),reserve=22400,check="--check"in sys.argv)
    elif cmd=="seal":
        freeze(sys.argv[2])
    elif cmd=="forecast":
        evaluate(sys.argv[2],sys.argv[3:])
    else:
        {"test":test,"pilot":pilot}[cmd]()
