"""Same training schedule as the delayed-cue prototype with candidate-dependent inputs and labels."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
from jobs39 import run,job
import phase_plant39 as sim
import prepare_learn39 as old
from phase_plant39 import pred,d,data,CAL,TRAIN,PILOT,ROOT,R,CASES
from prepare_learn39 import setup,local,build,objective,estimate,label,EPOCHS,BATCH,save_torch,UNIQUE,t,nn
from phase_data39 import VARIANTS,ROUTES

ITEMS=[("signal",*r)for r in ROUTES]+[("value",*r)for r in VARIANTS]
assert len(ITEMS)==14
CHECK=R/"phase_fit_pilot.json"
LOCK=ROOT/"fit/locked.json"
STATIC=[Path(q.__file__)for q in (data,pred,sim,old)]+old.STATIC


def source():
    return {**sim.source(),**signed(__file__,*STATIC)}


def parent(m):
    return m if m in pred.model.VARIANTS else "arrival"


def evidence(v,q,measurement,name):
    x=old.evidence(v,q,measurement)
    np.testing.assert_array_equal(x[...,55:63],
        np.broadcast_to(d.ACTIONS[None,:,None,:].astype("f"),x[...,55:63].shape))
    x[...,55:63]=data.pulse(name)[None,:,None,:]
    return x


def value(v,q,variant,name):
    assert set(v)=={"cmd","packet","options"} and (name,variant)in VARIANTS
    n=len(v["cmd"])
    p=q["cost"]
    reference=p[:,:1,:,:,:1]
    delta=p-reference
    delta[...,0]*=-1.
    suffix=data.candidate(v["options"],name)
    axis=pred.DELAY if name=="delay"else pred.LOADS
    def expand(a):
        return np.broadcast_to(a,(n,7,2,2,17,a.shape[-1]))
    known=np.column_stack([local(v),q["current"]])
    common=np.concatenate([expand(known[:,None,None,None,None]),expand(v["options"][:,None,:,None,None]),
       expand(data.pulse(name)[None,:,None,None,None]),expand(np.array(axis)[None,None,None,:,None,None]),
       expand(suffix[:,None,:,None])],-1)
    assert common.shape[-1]==104
    body=q["head"]
    state=q["end"]
    # Summaries are conditioned on one mechanical hypothesis and one planned feedback action.
    pulse=np.concatenate([state,body[...,-1,:],np.abs(body).max(3)],-1)
    motion=q["final"]
    after=np.concatenate([motion[...,0,:],motion[...,-1,:],motion.mean(5),
        q["peak_time"][...,None].astype("f")/27.],-1)
    extras=np.concatenate([expand(pulse[:,:,None,:,None]),p,delta,after],-1)
    if variant=="blindphysics":
        extras=np.zeros_like(extras)
    x=np.concatenate((common,extras),-1).astype("f")
    assert x.shape==(n,7,2,2,17,152) and np.isfinite(x).all()
    if name=="local":
        np.testing.assert_array_equal(x[...,0,:],x[...,1,:])
    return x


def dataset(k,kind,name,m):
    assert k in TRAIN or k==PILOT
    v=data.get(k)
    q=pred.get(k,name,parent(m))
    if kind=="signal":
        x=evidence(v,q,sim.prefix(k,name,"early"),name)
        return x,np.broadcast_to(np.array([0.,1.],"f")[None,None,:,None],(*x.shape[:-1],1)).copy()
    x=value(v,q,m,name)
    y=label(sim.charges(k,name,"early",True))
    if name=="local":
        return x[...,UNIQUE,:],y[...,UNIQUE,:]
    return x,y


def paths(kind,name,m,s):
    file=ROOT/"fit"/f"{kind}_{name}_{m}_{s}.pt"
    return file,file.with_suffix(".resume"),file.with_suffix(".json")


def load_sets(kind,name,m,test=False):
    rows=dataset(PILOT,kind,name,m)
    if test:
        x,y=[t.from_numpy(np.ascontiguousarray(v)).cuda()for v in rows]
    else:
        x=t.empty((4096,*rows[0].shape[1:]),device="cuda")
        y=t.empty((4096,*rows[1].shape[1:]),device="cuda")
        for j,k in enumerate(TRAIN):
            a,b=dataset(k,kind,name,m)
            x[512*j:512*(j+1)].copy_(t.from_numpy(np.ascontiguousarray(a)))
            y[512*j:512*(j+1)].copy_(t.from_numpy(np.ascontiguousarray(b)))
    sd,avg=t.std_mean(x.reshape(-1,x.shape[-1]),dim=0,correction=0)
    sd=sd.clamp_min(1.e-6)
    x.sub_(avg).div_(sd).clamp_(-8.,8.)
    return x,y,avg,sd


def train_one(kind,name,m,s,x,y,avg,sd,test=False):
    setup(s)
    net=build(kind).cuda()
    start=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes()for v in net.parameters())).hexdigest()
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003,fused=True)
    total=4096*EPOCHS[kind]//BATCH[kind]
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=total,eta_min=.0001)
    f,ck,r=paths(kind,name,m,s)
    records=[]
    if not test:
        version=dict(source=source(),prefix=sha(pred.LOCK),labels=sha(sim.TRAINED),seed=s,model=m,case=name,kind=kind)
        if r.exists():
            assert read(r)["version"]==version and read(r)["model"]==sha(f)and read(r)["resume"]==sha(ck)
            return
        if ck.exists():
            a=t.load(ck,map_location="cpu",weights_only=True)
            assert a["version"]==version
            net.load_state_dict(a["weights"])
            opt.load_state_dict(a["optimizer"])
            scheduler.load_state_dict(a["rate"])
            records=a["records"]
    for step in range(len(records),2 if test else EPOCHS[kind]):
        rng=np.random.default_rng([393632,step,s])
        order=rng.permutation(len(x))
        loss_log=[]
        for ix in t.as_tensor(order,device=x.device).split(BATCH[kind]):
            u=x.index_select(0,ix)
            v=y.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            pred0=net(u.reshape(-1,u.size(-1))).reshape_as(v)
            z=objective(kind,m,pred0,v)
            z.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            scheduler.step()
            loss_log.append(t.stack([z.detach(),norm.detach()]))
        values=t.stack(loss_log).mean(0).cpu().numpy()
        assert np.isfinite(values).all()and values[1]>0.
        records.append(dict(epoch=step+1,samples=digest(order),loss=float(values[0]),gradient=float(values[1])))
        if not test:
            save_torch(ck,dict(version=version,weights=net.state_dict(),optimizer=opt.state_dict(),
                       rate=scheduler.state_dict(),records=records))
            print(kind,name,m,s,step+1,values,flush=True)
    if test:
        return net,records
    assert scheduler.last_epoch==total
    save_torch(f,dict(net=net.state_dict(),center=avg.cpu(),scale=sd.cpu()))
    write(r,dict(version=version,model=sha(f),resume=sha(ck),steps=total,records=records,start=start))


def train(kind,name,m):
    setup()
    assert (kind,name,m)in ITEMS and read(CHECK)["source"]==source()
    ds=load_sets(kind,name,m)
    for seed in SEEDS:
        train_one(kind,name,m,seed,*ds)


def seal():
    registry={}
    curves=[]
    for kind in EPOCHS:
        for s in SEEDS:
            schedules=[]
            roots=[]
            for _,name,m in [v for v in ITEMS if v[0]==kind]:
                f,ck,r=paths(kind,name,m,s)
                q=read(r)
                assert q["version"]["source"]==source()and q["model"]==sha(f)and q["resume"]==sha(ck)
                total=4096*EPOCHS[kind]//BATCH[kind]
                assert q["steps"]==total
                a=t.load(ck,map_location="cpu",weights_only=True)
                w=t.load(f,map_location="cpu",weights_only=True)
                assert a["rate"]["last_epoch"]==total
                assert all(int(v["step"])==total for v in a["optimizer"]["state"].values())
                assert all(t.equal(w["net"][k],v)for k,v in a["weights"].items())
                registry[f.stem]=sha(r)
                roots.append(q["start"])
                schedules.append([v["samples"]for v in q["records"]])
                for v in q["records"]:
                    curves.append(dict(kind=kind,case=name,model=m,seed=s,epoch=v["epoch"],loss=v["loss"],gradient=v["gradient"]))
            assert len(set(roots))==1 and all(a==schedules[0]for a in schedules)
    assert len(registry)==42 and len(curves)==960
    export(R/"phase_fit_curves.csv",curves)
    write(LOCK,dict(source=source(),models=registry,signals=18*2048,values=24*4096,
         inputs=sha(sim.TRAINED),curves=sha(R/"phase_fit_curves.csv")))
    print(len(registry),len(curves),flush=True)


def readout(kind,name,m,s):
    f,_,r=paths(kind,name,m,s)
    assert read(LOCK)["models"][f.stem]==sha(r) and read(r)["model"]==sha(f)
    q=t.load(f,map_location="cpu",weights_only=True)
    network=build(kind)
    network.load_state_dict(q["net"])
    return network.cuda().eval(),q["center"].cuda(),q["scale"].cuda()


@t.inference_mode()
def estimate(models,x,kind):
    z=t.from_numpy(np.ascontiguousarray(x.reshape(-1,x.shape[-1]))).cuda()
    result=[]
    for f,loc,sd in models:
        values=[]
        for portion in z.split(4096):
            size=len(portion)
            if size<4096:
                portion=fun.pad(portion,(0,0,0,4096-size))
            raw=f(((portion-loc)/sd).clamp(-8.,8.))[:size]
            values.append(raw.sigmoid()if kind=="signal"else t.cat([2.*raw[:,:2],raw[:,2:].sigmoid()],-1))
        result.append(t.cat(values).cpu().numpy())
    return np.mean(result,axis=0,dtype="d").reshape(*x.shape[:-1],-1)


def pilot():
    setup()
    v=data.get(PILOT)
    probes=[]
    for name,m in VARIANTS:
        q=pred.get(PILOT,name,parent(m))
        z=sim.prefix(PILOT,name,"early")
        x=evidence(v,q,z,name)
        alt=z.copy()
        alt[:,:,1]*=-1
        np.testing.assert_array_equal(x[:,:,0],evidence(v,q,alt,name)[:,:,0])
        np.testing.assert_array_equal(x,evidence(dict(v,options=v["options"]*-11.),q,z,name))
        if name=="pulse":
            np.testing.assert_array_equal(x,old.evidence(v,q,z))
        a=value(v,q,m,name)
        if name=="lead":
            b=value(v,q,"blindphysics",name)
            assert not b[...,104:].any()
            np.testing.assert_array_equal(a[...,:104],b[...,:104])
        if name!="local":
            np.testing.assert_array_equal(a[...,84:104],
                np.broadcast_to(data.candidate(v["options"],name)[:,None,:,None],a[...,84:104].shape))
        probes.append(dict(case=name,model=m,design=list(a.shape),input=list(x.shape)))
    for kind,name,m in ITEMS:
        x,y,mu,sd=load_sets(kind,name,m,True)
        f,r=train_one(kind,name,m,6101,x,y,mu,sd,True)
        g,s=train_one(kind,name,m,6101,x,y,mu,sd,True)
        assert r==s and all(t.equal(a,b)for a,b in zip(f.parameters(),g.parameters()))
        print(kind,name,m,x.shape,r[-1]["loss"],flush=True)
    write(CHECK,dict(source=source(),tables=probes,initial=sha(pred.CHECK),real=sha(sim.PILOT_FILE)))


def graph():
    for kind,name,m in ITEMS:
        yield job("_".join([kind,name,m]),["phase_learn39.py","train",kind,name,m],
                  [p for s in SEEDS for p in paths(kind,name,m,s)],sources=STATIC,
                  inputs=[CHECK,sim.TRAINED,pred.LOCK],pool="gpu")
    yield job("seal",["phase_learn39.py","seal"],[R/"phase_fit_curves.csv",LOCK],
              deps=["_".join(i)for i in ITEMS],sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="pilot":
        pilot()
    elif cmd=="train":
        train(*sys.argv[2:])
    elif cmd=="seal":
        seal()
    else:
        assert cmd=="queue"
        run("phasefit",graph(),dict(cpu=1,gpu=5),reserve=24500,check="--check"in sys.argv)
