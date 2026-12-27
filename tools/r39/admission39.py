"""Candidate-conditional realized utility and risk. Data access separated at the feature boundary."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
import torch as t
from torch import nn
from torch.nn import functional as fun
import arrival_truth39 as truth
from arrival_truth39 import pr,d,ROOT,CTRL,R,STAGES,MATRIX,PILOT,CUTS,CASE,KEY,ROLE,menu,sim
from latent_train38 import save_torch

NEW=pr.OPTIONS
TYPES=(*NEW,"history","mean","center","independent")
POLICIES=(*TYPES,"raw_gain")
FIRST=POLICIES[0]
assert FIRST=="arrival"and len(POLICIES)==20
LEVELS=(.005,.01,.015,.02,.03,.04,.06,.08,.10,.12,.15,.20)
SUPPORT=36
DIM=246
BEGIN=148
GRAD=2.
EPOCHS=10
BATCH=16
STEPS=5120
MATH=R/"admission_pilot.json"
LOCK=CTRL/"network/frozen.json"
CUT=pr.PHASE.index("reverse")
assert CUT==2


def source():
    return {**truth.source(),**signed(__file__,SRC/"base39.py",CODE/"tools/r38/latent_train38.py")}


def model(mode):
    assert mode in POLICIES
    return mode if mode in NEW else FIRST


def setup(s=6101):
    t.set_num_threads(1)
    t.manual_seed(s)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False


def observed(v,output,mode):
    """Only features of sensor history and this candidate. No group, time index, latent label or role."""
    assert mode in POLICIES
    assert set(v)==set(pr.net.PS)
    a=output["expected"]
    k,n,j,w=a.shape
    assert k==3 and n%2==0 and j==17 and w==9
    actions=menu()
    np.testing.assert_array_equal(actions[0],actions[1])
    signal=v["signal"][...,[0,1,2,3,4,5,6,7,20]].reshape(k,n,-1)
    repeat=lambda x:np.broadcast_to(x[:,:,None,:],(k,n,15,x.shape[-1]))
    common=np.concatenate([repeat(signal),repeat(v["goal"]),np.broadcast_to(actions[None,None,2:],(k,n,15,20))],-1)
    assert common.shape[-1]==BEGIN
    p=output.get("prob",np.zeros((k,n),dtype="f"))
    amp=output.get("amplitude",np.zeros((k,n),dtype="f"))
    mass=output["weights"]
    if mass.shape[-1]==1:
        mass=np.concatenate((mass,np.zeros_like(mass)),axis=-1)
    header=np.concatenate((v["state"],output["coordinates"],output["external"][...,None],
                            p[...,None],amp[...,None],mass),-1)
    assert header.shape==(k,n,44)
    motion=a[:,:,2:]-a[:,:,:1]
    motion[...,0]*=-1.
    details=output["support"][:,:,2:]
    assert details.shape[-1]==SUPPORT
    x=np.concatenate((common,repeat(header),a[:,:,2:],motion,details),axis=-1).astype("f",copy=False)
    assert x.shape==(3,n,15,DIM)
    if mode=="history":
        x[...,BEGIN:]=0.
    elif mode=="mean":
        x[...,-SUPPORT:]=0.
    elif mode=="center":
        x[...,-(SUPPORT//2):]=0.
    assert np.isfinite(x).all()
    return x


def labels(y,mode):
    # Only the physically realized costs, no event thresholding on fitted estimates.
    c=y["cost"]
    diff=c[:,:,2:]-c[:,:,:1]
    gain=-diff[...,0]
    charges=diff[...,1:]>sim.EPS
    adverse=charges.any(-1)
    utility=np.where(adverse,0.,gain)
    target=np.concatenate((np.stack((.5*gain,.5*utility,adverse,gain< -sim.EPS),axis=-1),charges),-1)
    k,n,j,p=target.shape
    assert (k,j,p)==(3,15,16)
    if mode!="independent":
        same=y["equal"]
        pair=target.reshape(k,n//2,2,j,p)
        truth_pair=pair[same]
        truth_pair[...,:2]=truth_pair[...,:2].mean(1,keepdims=True)
        truth_pair[...,2:]=truth_pair[...,2:].max(1,keepdims=True)
        pair[same]=truth_pair
        np.testing.assert_array_equal(pair[:,:,0][same],pair[:,:,1][same])
    return target.astype("f")


def parent(x):
    return x.reshape(3,-1,2,15,x.shape[-1]).transpose(1,0,2,3,4)


def training_data(mode):
    x=t.empty((8192,3,2,15,DIM),device="cuda")
    y=t.empty((8192,3,2,15,16),device="cuda")
    for j,k in enumerate(MATRIX["fit"]):
        assert ROLE[k]=="fit"
        hist=d.features(k)
        projected=pr.read_one(k,model(mode))
        v=observed(hist,projected,mode)
        actual=truth.get(k)
        w=labels(actual,mode)
        np.testing.assert_array_equal(v[:,::2][actual["equal"]],v[:,1::2][actual["equal"]])
        where=slice(j*512,(j+1)*512)
        x[where].copy_(t.from_numpy(parent(v)))
        y[where].copy_(t.from_numpy(parent(w)))
    return x,y


def build():
    return nn.Sequential(nn.Linear(DIM,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,16))


def loss(output,y):
    value=(output[:,:2]-y[:,:2]).square().mean(0)
    terms=fun.binary_cross_entropy_with_logits(output[:,2:],y[:,2:],reduction="none").mean(0)
    score=value.sum()+terms[0]+.25*(terms[1]+terms[2:].mean())
    return score,t.stack([score,value[0],value[1],terms[0],terms[1],terms[2:].mean()])


def files(m,s):
    assert m in TYPES and s in SEEDS
    base=CTRL/"network"/f"{m}_{s}"
    return [base.with_suffix(u)for u in (".pt",".resume",".json")]


def normalize(x):
    spread,center=t.std_mean(x.flatten(0,-2),dim=0,correction=0)
    spread=spread.clamp_min(1.e-6)
    x.sub_(center).div_(spread).clamp_(-8.,8.)
    assert t.isfinite(x).all()
    return center,spread


def fit_one(x,y,m,s,center,scale,trial=False):
    setup(s)
    n=len(x)
    assert n%BATCH==0 and n==(64 if trial else 8192)
    actor=build().cuda()
    start=hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes()for p in actor.parameters())).hexdigest()
    opt=t.optim.AdamW(actor.parameters(),lr=.002,weight_decay=.003,fused=True)
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=.0001)
    path,ck,r=files(m,s)
    trace=[]
    if not trial:
        version=dict(mode=m,seed=s,source=source(),targets=sha(truth.seal("fit")),initial=start)
        if r.exists():
            assert read(r)["version"]==version and read(r)["weight"]==sha(path)and read(r)["reload"]==sha(ck)
            return
        if ck.exists():
            old=t.load(ck,map_location="cpu",weights_only=True)
            assert old["version"]==version
            actor.load_state_dict(old["model"])
            opt.load_state_dict(old["opt"])
            scheduler.load_state_dict(old["rate"])
            trace=old["trace"]
            del old
    for i in range(len(trace),1 if trial else EPOCHS):
        rng=np.random.default_rng([392711,s,i])
        index=rng.permutation(n)
        meters=[]
        for q in t.as_tensor(index,device="cuda").split(BATCH):
            xv=x.index_select(0,q).reshape(-1,DIM)
            yv=y.index_select(0,q).reshape(-1,16)
            opt.zero_grad(set_to_none=True)
            value,stats=loss(actor(xv),yv)
            value.backward()
            norm=nn.utils.clip_grad_norm_(actor.parameters(),GRAD,foreach=True)
            opt.step()
            scheduler.step()
            meters.append(t.cat([stats.detach(),norm[None]]))
        epoch=t.stack(meters).mean(0)
        assert t.isfinite(epoch).all() and epoch[-1]>0.
        trace.append(dict(epoch=i+1,order=digest(index),stats=epoch.tolist(),rate=opt.param_groups[0]["lr"]))
        if not trial:
            save_torch(ck,dict(version=version,model=actor.state_dict(),opt=opt.state_dict(),
                        rate=scheduler.state_dict(),trace=trace))
            print(m,s,i+1,*np.round(epoch.cpu().numpy(),5),flush=True)
    if trial:
        return actor,trace
    assert len(trace)==EPOCHS and scheduler.last_epoch==STEPS
    assert all(int(q["step"])==STEPS for q in opt.state.values())
    save_torch(path,dict(model=actor.state_dict(),center=center.cpu(),scale=scale.cpu()))
    write(r,dict(version=version,weight=sha(path),reload=sha(ck),steps=STEPS,trace=trace,
                 memory=round(t.cuda.max_memory_reserved()/2**20)))


def train(m):
    setup()
    assert m in TYPES and read(MATH)["source"]==source()
    x,y=training_data(m)
    center,scale=normalize(x)
    for s in SEEDS:
        fit_one(x,y,m,s,center,scale)


def freeze():
    receipts={}
    epochs=[]
    for s in SEEDS:
        checks=[]
        initial=[]
        for m in TYPES:
            f,ck,r=files(m,s)
            record=read(r)
            assert record["version"]["source"]==source() and record["version"]["targets"]==sha(truth.seal("fit"))
            assert record["weight"]==sha(f)and record["reload"]==sha(ck)and record["steps"]==STEPS
            saved=t.load(ck,map_location="cpu",weights_only=True)
            model=t.load(f,map_location="cpu",weights_only=True)
            assert all(t.equal(model["model"][k],v)for k,v in saved["model"].items())
            assert {int(v["step"])for v in saved["opt"]["state"].values()}=={STEPS}
            assert saved["trace"]==record["trace"] and saved["rate"]["last_epoch"]==STEPS
            checks.append([q["order"]for q in saved["trace"]])
            initial.append(record["version"]["initial"])
            receipts[f.stem]=sha(r)
            for q in saved["trace"]:
                epochs.append(dict(mode=m,seed=s,step=q["epoch"]*512,lr=q["rate"],
                              **dict(zip(("total","raw","qualified","bad","harm","charges","grad"),q["stats"],strict=True))))
        assert len(set(initial))==1 and all(r==checks[0]for r in checks)
    assert len(receipts)==57 and len(epochs)==570
    export(R/"admission_curve.csv",epochs)
    write(LOCK,dict(receipts=receipts,source=source(),targets=sha(truth.seal("fit")),updates=STEPS*len(receipts),
                    curve=sha(R/"admission_curve.csv")))
    print("frozen",len(receipts),len(epochs),flush=True)


def unpack(m,s):
    f,ck,r=files(m,s)
    assert read(LOCK)["receipts"][f.stem]==sha(r)
    assert read(r)["weight"]==sha(f)
    q=t.load(f,map_location="cpu",weights_only=True)
    actor=build()
    actor.load_state_dict(q["model"])
    return actor.cuda().eval(),q["center"].cuda(),q["scale"].cuda()


@t.inference_mode()
def query(ensemble,x):
    rows=t.from_numpy(x.reshape(-1,DIM)).cuda()
    result=[]
    for actor,center,scale in ensemble:
        sections=[]
        for batch in rows.split(1440):
            y=actor(((batch-center)/scale).clamp(-8.,8.))
            sections.append(t.cat([2.*y[:,:2],y[:,2:].sigmoid()],-1))
        result.append(t.cat(sections).cpu().numpy())
    mean=np.mean(result,axis=0,dtype="d")
    assert np.isfinite(mean).all()
    return mean.reshape(*x.shape[:-1],16)


def pilot():
    setup()
    vis=d.features(PILOT)
    heads={s:pr.get_model("arrival",s,True)for s in SEEDS}
    paths=pr.expand(pr.compute(PILOT,"arrival",heads)[0])
    full=observed(vis,paths,"arrival")
    y=truth.get(PILOT)
    response=labels(y,"arrival")
    original=labels(y,"independent")
    assert not np.array_equal(response,original)
    np.testing.assert_allclose(response[...,:2].mean(1),original[...,:2].mean(1),atol=1.e-6)
    for m,width in (("history",BEGIN),("mean",DIM-SUPPORT),("center",DIM-18),("independent",DIM)):
        candidate=observed(vis,paths,m)
        np.testing.assert_array_equal(candidate[...,:width],full[...,:width])
        assert not candidate[...,width:].any()
    x=t.from_numpy(parent(full).copy()).cuda()
    target=t.from_numpy(parent(response).copy()).cuda()
    center,scale=normalize(x)
    net,trace=fit_one(x,target,"arrival",6101,center,scale,True)
    again,another=fit_one(x,target,"arrival",6101,center,scale,True)
    assert trace==another and all(t.equal(p,b)for p,b in zip(net.parameters(),again.parameters()))
    args=[(net,center,scale)]
    pred=query(args,full)
    np.testing.assert_array_equal(pred[:,::2][y["equal"]],pred[:,1::2][y["equal"]])
    f=np.random.default_rng(392715).permutation(128)
    q=query(args,full[:,f].copy())
    gap=float(abs(q-pred[:,f]).max())
    assert gap<1.e-5
    write(MATH,dict(source=source(),samples=int(full[...,0].size),features=DIM,checks=trace,
               permutation=gap,train_labels=sha(truth.files(PILOT)[-1]),
               parameters=sum(p.numel()for p in net.parameters())))
    print(DIM,pred.shape,trace[0]["stats"],gap,flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="train":
        train(sys.argv[2])
    else:
        {"pilot":pilot,"freeze":freeze}[cmd]()
