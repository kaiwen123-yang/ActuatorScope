"""Matched 17-trajectory libraries. Conditional scoring is learned from the same new parents and schedule."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
from jobs39 import job,run
import menu_data39 as data
import menu_execute39 as sim
import menu_predict39 as pred
import prepare_learn39 as old
import phase_learn39 as leader
from menu_data39 import ROOT,R,TRAIN,TEST,PILOT,LIBRARIES,d,plant,pool
from prepare_learn39 import t,nn,setup,save_torch,local,objective

METHODS=(*LIBRARIES,"static","blind","nodiff")
STATIC=[Path(q.__file__)for q in (data,sim,pred,old,leader,plant,pool)]+[CODE/"tools/r38/latent_train38.py"]
CHECK=R/"motion_train_pilot.json"
LOCK=ROOT/"model/values.json"
WIDTH=155


def source():
    return {**pred.source(),**sim.source(),**signed(__file__,*STATIC)}


def parent(m):
    return m if m in pred.MODES else "balanced"


def library(m):
    return m if m in LIBRARIES else "balanced"


def files(m,s):
    f=ROOT/"model"/f"{m}_{s}"
    return f.with_suffix(".pt"),f.with_suffix(".resume"),f.with_suffix(".json")


def design(v,q,m):
    assert set(v)=={"cmd","packet","options"}and m in METHODS
    n=len(v["cmd"])
    offsets,coef=data.menu(v["options"],library(m))
    header=np.column_stack([local(v),q["current"]])
    price=q["cost"]
    delta=price-price[:,:1,:,:,:1]
    delta[...,0]*=-1
    body=q["head"]
    joint=np.concatenate([q["end"],body[...,-1,:],abs(body).max(3)],-1)
    if "forecast"in q:
        summary=q["forecast"]
    else:
        z=q["final"]
        summary=np.concatenate([z[...,0,:],z[...,-1,:],z.mean(5)],-1)
    fields=[header[:,None,None,None,None],v["options"][:,None,:,None,None],
            plant.pulse("original")[None,:,None,None,None],np.array(pred.LOADS)[None,None,None,:,None,None],
            offsets[:,None,:,None],coef[None,None,None,None],
            joint[:,:,None,:,None],price,delta,summary,q["peak_time"][...,None].astype("f")/27.]
    x=np.empty((n,7,2,2,17,WIDTH),"f")
    i=0
    for field in fields:
        x[...,i:i+field.shape[-1]]=field
        i+=field.shape[-1]
    if m=="blind":
        x[...,107:]=0.
    assert i==WIDTH and np.isfinite(x).all()
    return x


def dataset(m,test=False):
    keys=[PILOT]if test else TRAIN
    n=64 if test else 8192
    x=t.empty((n,7,2,2,17,WIDTH),device="cuda")
    y=t.empty((n,7,2,2,17,4),device="cuda")
    j=0
    for k in keys:
        v=data.get(k)
        q=pred.get(k,parent(m))
        a=sim.target(k,library(m))
        y[j:j+len(a)].copy_(t.from_numpy(np.ascontiguousarray(a)))
        for start in range(0,len(a),128):
            iv=slice(start,start+128)
            cut=lambda obj:{k:v[iv]for k,v in obj.items()}
            b=design(cut(v),cut(q),m)
            x[j+start:j+start+len(b)].copy_(t.from_numpy(b))
        j+=len(a)
        print(k,m,j,flush=True)
    assert j==n
    sd,avg=t.std_mean(x.reshape(-1,WIDTH),dim=0,correction=0)
    sd=sd.clamp_min(1.e-6)
    x.sub_(avg).div_(sd).clamp_(-8.,8.)
    return x,y,avg,sd


def build():
    return nn.Sequential(nn.Linear(WIDTH,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,4))


def train_one(m,s,x,y,avg,sd,test=False):
    kind="value"
    setup(s)
    net=build().cuda()
    start=hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes()for v in net.parameters())).hexdigest()
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003,fused=True)
    total=8192
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=total,eta_min=.0001)
    f,ck,r=files(m,s)
    records=[]
    if not test:
        version=dict(source=source(),prefix=sha(pred.LOCK),labels=sha(sim.FIT),seed=s,model=m,kind=kind)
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
    for step in range(len(records),2 if test else 16):
        rng=np.random.default_rng([393632,step,s])
        order=rng.permutation(len(x))
        loss_log=[]
        for ix in t.as_tensor(order,device=x.device).split(16):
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


def train(m):
    setup()
    assert m in METHODS
    x=dataset(m)
    for seed in SEEDS:
        train_one(m,seed,*x)


def seal():
    registry={}
    curves=[]
    for s in SEEDS:
        schedule=[]
        for m in METHODS:
            f,ck,r=files(m,s)
            q=read(r)
            assert q["version"]==dict(source=source(),prefix=sha(pred.LOCK),labels=sha(sim.FIT),seed=s,model=m,kind="value")
            assert q["model"]==sha(f)and q["resume"]==sha(ck)and q["steps"]==8192
            a,b=[t.load(z,map_location="cpu",weights_only=True)for z in (ck,f)]
            assert all(t.equal(b["net"][k],w)for k,w in a["weights"].items())
            assert a["rate"]["last_epoch"]==8192 and all(int(v["step"])==8192 for v in a["optimizer"]["state"].values())
            registry[f.stem]=sha(r)
            schedule.append((q["start"],tuple(v["samples"]for v in q["records"])))
            for v in q["records"]:
                curves.append(dict(model=m,seed=s,epoch=v["epoch"],loss=v["loss"],gradient=v["gradient"]))
        assert len(set(schedule))==1
    export(R/"motion_training.csv",curves)
    write(LOCK,dict(source=source(),models=registry,steps=21*8192,labels=sha(sim.FIT),forecasts=sha(pred.LOCK)))


def readout(m,s):
    f,_,r=files(m,s)
    assert read(LOCK)["models"][f.stem]==sha(r)and read(r)["model"]==sha(f)
    weights=t.load(f,map_location="cpu",weights_only=True)
    model=build()
    model.load_state_dict(weights["net"])
    return model.cuda().eval(),weights["center"].cuda(),weights["scale"].cuda()


def pilot():
    setup()
    v=data.get(PILOT)
    q=pred.get(PILOT,"original")
    reference=leader.value(v,q,"arrival","lead")
    ours=design(v,q,"original")
    np.testing.assert_array_equal(reference,np.concatenate((ours[...,:104],ours[...,107:]),-1))
    assert not ours[...,104:107].any()
    parts=[]
    for m in METHODS:
        x,y,avg,sd=dataset(m,True)
        net,a=train_one(m,6101,x,y,avg,sd,True)
        second,b=train_one(m,6101,x,y,avg,sd,True)
        assert a==b and all(t.equal(z,u)for z,u in zip(net.parameters(),second.parameters()))
        # Include a tail batch in the forward check.
        raw=old.estimate([(net,avg,sd)],design(v,pred.get(PILOT,parent(m)),m),"value")
        assert tuple(raw.shape)==tuple(y.shape)
        parts.append(dict(model=m,epoch=2,value=a[-1]["loss"]))
    write(CHECK,dict(source=source(),partial=True,items=parts,reference=True,
         inputs=sha(pred.CHECK),truth=sha(sim.CHECK)))
    print(parts,flush=True)


def graph():
    for m in METHODS:
        yield job(m,["menu_learn39.py","train",m],[f for s in SEEDS for f in files(m,s)],pool="gpu",
                 sources=STATIC,inputs=[CHECK,pred.LOCK,sim.FIT,data.LOCK])
    yield job("seal",["menu_learn39.py","seal"],[LOCK,R/"motion_training.csv"],deps=METHODS,sources=STATIC)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("motionlearn",graph(),dict(cpu=1,gpu=4),reserve=32500,check="--check"in sys.argv)
    elif cmd=="train":
        train(sys.argv[2])
    elif cmd=="pilot":
        pilot()
    else:
        assert cmd=="seal"
        seal()
