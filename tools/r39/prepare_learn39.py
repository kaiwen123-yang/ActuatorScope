"""Conditional actuator value and an observation channel trained only on the early payload task."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
import torch as t
from torch import nn
from torch.nn import functional as fun
import prepare_truth39 as sim
from prepare_truth39 import pred,d,TRAIN,CAL,TEST,PILOT,ROOT,R,ACTIONS,menu
from jobs39 import run,job
from latent_train38 import save_torch

MODELS=(*pred.VARIANTS,"nodiff","blindphysics")
ITEMS=tuple((kind,m)for kind,names in (("signal",pred.VARIANTS),("value",MODELS))for m in names)
EPOCHS=dict(signal=32,value=16)
BATCH=dict(signal=64,value=16)
UNIQUE=[0,*range(2,17)]
CHECK=R/"prepare_learning_pilot.json"
LOCK=ROOT/"learn/frozen.json"
STATIC=[Path(q.__file__)for q in (d,pred,sim)]+[CODE/"tools/r38/latent_train38.py"]


def source():
    return {**sim.source(),**signed(__file__,*STATIC)}


def parent(mode):
    return mode if mode in pred.VARIANTS else pred.FOCAL


def setup(s=6101):
    t.manual_seed(s)
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.backends.cudnn.allow_tf32=False
    t.backends.cuda.matmul.allow_tf32=False


def local(v):
    return np.column_stack([v["cmd"][:,-6:],v["packet"][:,-6:].reshape(len(v["cmd"]),-1)])


def evidence(v,q,measurement):
    # The third dimension indexes independent visits on which the same function
    # is applied. Never concatenate the two visits' real measurements.
    assert set(v)=={"cmd","packet","options"}
    n,p,b,L,_=measurement.shape
    assert L==8 and p==7
    prior=q["head"][...,:3].astype("d")
    residual=measurement[:,:,:,None]-prior[:,:,None]
    normalize=np.array([.002,.12,.08])
    innovations=np.arcsinh(residual/normalize)
    weight=np.concatenate((local(v),q["current"]),-1)
    repeat=lambda a:np.broadcast_to(a,(n,p,b,a.shape[-1]))
    before=prior.reshape(n,p,1,-1)
    pieces=[repeat(weight[:,None,None]),repeat(ACTIONS[None,:,None]),repeat(before),
        measurement.reshape(n,p,b,-1),innovations.reshape(n,p,b,-1),
        (innovations**2).mean((-1,-2))]
    x=np.concatenate(pieces,-1).astype("f")
    assert x.shape==(n,p,b,185)and np.isfinite(x).all()
    return x


def value(v,q,variant):
    assert set(v)=={"cmd","packet","options"} and variant in MODELS
    n=len(v["cmd"])
    p=q["cost"]
    reference=p[:,:1,:,:,:1]
    delta=p-reference
    delta[...,0]*=-1.
    suffix=menu()
    def expand(a):
        return np.broadcast_to(a,(n,7,2,2,17,a.shape[-1]))
    known=np.column_stack([local(v),q["current"]])
    common=np.concatenate([expand(known[:,None,None,None,None]),expand(v["options"][:,None,:,None,None]),
       expand(ACTIONS[None,:,None,None,None]),expand(np.array(pred.LOADS)[None,None,None,:,None,None]),
       expand(suffix[None,None,None,None])],-1)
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
    np.testing.assert_array_equal(x[...,0,:],x[...,1,:])
    return x


def label(cost):
    delta=cost-cost[:,:1,:,:,:1]
    gain=-delta[...,0]
    hit=(delta[...,1:]>1.e-7).any(-1)
    harm=gain< -1.e-7
    qualified=np.where(hit,0.,gain)
    return np.stack([.5*gain,.5*qualified,hit,harm],-1).astype("f")


def dataset(k,kind,m):
    assert k in TRAIN or k==PILOT
    v=d.get(k)
    q=pred.get(k,parent(m))
    if kind=="signal":
        x=evidence(v,q,sim.prefix(k,"early"))
        return x,np.broadcast_to(np.array([0.,1.],"f")[None,None,:,None],(*x.shape[:-1],1)).copy()
    x=value(v,q,m)[...,UNIQUE,:]
    y=label(sim.charges(k,"early",True))[...,UNIQUE,:]
    return x,y


def build(kind):
    width=185 if kind=="signal"else 152
    return nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),
                 nn.Linear(96,1 if kind=="signal"else 4))


def objective(kind,mode,out,y):
    if kind=="signal":
        return fun.binary_cross_entropy_with_logits(out,y)
    e=out[...,:2]-y[...,:2]
    shift=e[...,1:,:]-e[...,:1,:]
    task=e.square().mean()*2.+fun.binary_cross_entropy_with_logits(out[...,2:],y[...,2:])*2.
    task=task+.25*shift.square().mean()
    if mode!="nodiff":
        task=task+.25*(shift[:,:,:,0]-shift[:,:,:,1]).square().mean()
    return task


def paths(kind,m,s):
    file=ROOT/"learn"/f"{kind}_{m}_{s}.pt"
    return file,file.with_suffix(".resume"),file.with_suffix(".json")


def load_sets(kind,m,test=False):
    rows=dataset(PILOT,kind,m)
    if test:
        x,y=[t.from_numpy(np.ascontiguousarray(v)).cuda()for v in rows]
    else:
        x=t.empty((4096,*rows[0].shape[1:]),device="cuda")
        y=t.empty((4096,*rows[1].shape[1:]),device="cuda")
        for j,k in enumerate(TRAIN):
            a,b=dataset(k,kind,m)
            x[512*j:512*(j+1)].copy_(t.from_numpy(np.ascontiguousarray(a)))
            y[512*j:512*(j+1)].copy_(t.from_numpy(np.ascontiguousarray(b)))
    sd,avg=t.std_mean(x.reshape(-1,x.shape[-1]),dim=0,correction=0)
    sd=sd.clamp_min(1.e-6)
    x.sub_(avg).div_(sd).clamp_(-8.,8.)
    return x,y,avg,sd


def train_one(kind,m,s,x,y,avg,sd,test=False):
    setup(s)
    net=build(kind).cuda()
    start=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes()for v in net.parameters())).hexdigest()
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003,fused=True)
    total=4096*EPOCHS[kind]//BATCH[kind]
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=total,eta_min=.0001)
    f,ck,r=paths(kind,m,s)
    records=[]
    if not test:
        version=dict(source=source(),prefix=sha(pred.LOCK),labels=sha(sim.TRAINED),seed=s,model=m,kind=kind)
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
            print(kind,m,s,step+1,values,flush=True)
    if test:
        return net,records
    assert scheduler.last_epoch==total
    save_torch(f,dict(net=net.state_dict(),center=avg.cpu(),scale=sd.cpu()))
    write(r,dict(version=version,model=sha(f),resume=sha(ck),steps=total,records=records,start=start))


def train(kind,m):
    setup()
    assert (kind,m)in ITEMS and read(CHECK)["source"]==source()
    ds=load_sets(kind,m)
    for seed in SEEDS:
        train_one(kind,m,seed,*ds)


def seal():
    registry={}
    curves=[]
    for kind in EPOCHS:
        for s in SEEDS:
            schedules=[]
            roots=[]
            for _,m in [v for v in ITEMS if v[0]==kind]:
                f,ck,r=paths(kind,m,s)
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
                    curves.append(dict(kind=kind,model=m,seed=s,epoch=v["epoch"],loss=v["loss"],gradient=v["gradient"]))
            assert len(set(roots))==1 and all(a==schedules[0]for a in schedules)
    assert len(registry)==24 and len(curves)==528
    export(R/"prepare_curves.csv",curves)
    write(LOCK,dict(source=source(),models=registry,signals=9*2048,values=15*4096,
         inputs=sha(sim.TRAINED),curves=sha(R/"prepare_curves.csv")))
    print(len(registry),len(curves),flush=True)


def readout(kind,m,s):
    f,_,r=paths(kind,m,s)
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
    v=d.get(PILOT)
    q=pred.get(PILOT,"arrival")
    z=sim.prefix(PILOT,"early")
    a=evidence(v,q,z)
    altered=z.copy()
    altered[:,:,1]*=-1
    np.testing.assert_array_equal(a[:,:,0],evidence(v,q,altered)[:,:,0])
    np.testing.assert_array_equal(a,evidence(dict(v,options=v["options"]*-11.),q,z))
    for m,kind in (("arrival","signal"),("arrival","value"),("nodiff","value"),("blindphysics","value")):
        x,y,mu,sd=load_sets(kind,m,True)
        f,r=train_one(kind,m,6101,x,y,mu,sd,True)
        g,s=train_one(kind,m,6101,x,y,mu,sd,True)
        assert r==s and all(t.equal(a,b)for a,b in zip(f.parameters(),g.parameters()))
        print(kind,m,x.shape,r[-1]["loss"],flush=True)
    a=value(v,q,"arrival")
    b=value(v,q,"blindphysics")
    assert not b[...,104:].any()
    np.testing.assert_array_equal(a[...,:104],b[...,:104])
    write(CHECK,dict(source=source(),candidate=a.shape,initial=sha(pred.CHECK),real=sha(sim.PROOF)))


def graph():
    for kind,m in ITEMS:
        yield job(kind+"_"+m,["prepare_learn39.py","train",kind,m],
                  [p for s in SEEDS for p in paths(kind,m,s)],sources=STATIC,inputs=[CHECK,sim.TRAINED,pred.LOCK],
                  pool="gpu")
    yield job("seal",["prepare_learn39.py","seal"],[R/"prepare_curves.csv",LOCK],
              deps=[a+"_"+b for a,b in ITEMS],sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="pilot":
        pilot()
    elif cmd=="train":
        train(sys.argv[2],sys.argv[3])
    elif cmd=="seal":
        seal()
    else:
        assert cmd=="queue"
        run("preparelearn",graph(),dict(cpu=1,gpu=4),reserve=23000,check="--check"in sys.argv)
