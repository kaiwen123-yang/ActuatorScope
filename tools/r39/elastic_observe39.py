"""Assimilate one real prefix. The last three future modes are a single observational class."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
from jobs39 import job,run
import torch as t
from torch import nn
from torch.nn import functional as fn
import elastic_prior39 as pred
import elastic_truth39 as truth
import prepare_learn39 as previous
from prepare_learn39 import setup,local
from latent_train38 import save_torch
from elastic_prior39 import WAYS,plant,d,data,ROOT,R,TRAIN,CAL,PILOT

MASS=np.array([.25,.25,.5])
CONF=np.array([.48,.65,.85])
EPOCHS=32
BATCH=64
LOCK=ROOT/"model/observer.json"
CALIBRATED=ROOT/"model/observation.json"
CHECK=R/"elastic_observe_pilot.json"
STATIC=[Path(v.__file__)for v in (data,pred,truth,plant,previous)]+[CODE/"tools/r38/latent_train38.py"]


def source():
    return {**pred.source(),**truth.source(),**signed(__file__,*STATIC)}


def design(v,q,y):
    # Independent dimension b here is the number of visits for which a real measurement is available.
    # Neither labels nor realized task sign nor the actual onset are used as inputs.
    n,p,b,L,_=y.shape
    assert p==7 and L==8 and set(v)=={"cmd","packet","options"}
    memory=np.column_stack([local(v),q["now"]])
    observed=y.reshape(n,p,b,24)
    prior=q["head"][...,1:4].astype("d")
    residual=np.arcsinh((y[:,:,:,None]-prior[:,:,None])/np.array([.002,.12,.08]))
    tile=lambda a:np.broadcast_to(a,(n,p,b,a.shape[-1]))
    fields=[tile(memory[:,None,None]),tile(plant.PULSE[None,:,None]),observed,
            tile(prior.reshape(n,p,1,72)),residual.reshape(n,p,b,72),
            tile(q["state"][...,:8].reshape(n,p,1,24))]
    x=np.concatenate(fields,-1).astype("f")
    assert x.shape==(n,p,b,255) and np.isfinite(x).all()
    return x


def inputs(k,mode):
    assert k in (*TRAIN,PILOT)
    q=pred.get(k,mode)
    v=data.get(k)
    h=truth.prefix(k,only=False)
    x=design(v,q,h["sensor"])
    error=h["end"][...,:8]-q["state"][...,:8]
    return x,error.astype("f")


def concatenate(mode,test=False):
    source=[inputs(k,mode)for k in ([PILOT]if test else TRAIN)]
    x,y=[t.from_numpy(np.concatenate(a)).cuda()for a in zip(*source)]
    sd,mean=t.std_mean(x.reshape(-1,x.size(-1)),dim=0,correction=0)
    sd=sd.clamp_min(1.e-6)
    unit=y.square().mean((0,1,2)).sqrt().clamp_min(1.e-5)
    return ((x-mean)/sd).clamp(-8.,8.),y/unit,mean,sd,unit


def network():
    return nn.Sequential(nn.Linear(255,160),nn.SiLU(),nn.Linear(160,128),nn.SiLU(),nn.Linear(128,27))


def prediction(y):
    return y[...,:3],(4.*(y[...,3:].reshape(*y.shape[:-1],3,8)/4.).tanh())


def loss(out,teacher):
    # Each row is supervised only at the slot corresponding to its own current coupling.
    logits,delta=prediction(out)
    hit=delta.diagonal(dim1=2,dim2=3).transpose(-1,-2)
    assert hit.shape==teacher.shape and logits.shape[2:]==(3,3)
    cls=-logits.log_softmax(-1).diagonal(dim1=2,dim2=3)
    risk=fn.smooth_l1_loss(hit,teacher,reduction="none").mean(-1)
    u=logits.new_tensor(MASS)
    return (cls*u).sum(-1).mean(),(risk*u).sum(-1).mean()


def files(mode,s):
    f=ROOT/"model"/f"observe_{mode}_{s}"
    return tuple(f.with_suffix(a)for a in (".pt",".resume",".json"))


def fit(mode,s,test=False):
    s=int(s)
    assert s in SEEDS and mode in WAYS
    setup(s)
    x,y,mu,sd,unit=concatenate(mode,test)
    net=network().cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003,fused=True)
    rate=t.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS*4096//BATCH,eta_min=.0001)
    f,ck,r=files(mode,s)
    log=[]
    info=dict(source=source(),way=mode,seed=s,prediction=sha(pred.CHECK if test else pred.LOCK),
         seen=sha(truth.PROBE if test else truth.FIT),start=digest(np.concatenate([a.detach().cpu().numpy().ravel()for a in net.parameters()])))
    if not test and ck.exists():
        previous0=t.load(ck,map_location="cpu",weights_only=True)
        assert previous0["signature"]==info
        log=previous0["log"]
        net.load_state_dict(previous0["weights"])
        rate.load_state_dict(previous0["rate"])
        opt.load_state_dict(previous0["optimizer"])
    for e in range(len(log),2 if test else EPOCHS):
        ids=np.random.default_rng([396371,s,e]).permutation(len(x))
        costs=[]
        for ix in t.as_tensor(ids,device=x.device).split(BATCH):
            a=x.index_select(0,ix)
            desired=y.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            raw=net(a.reshape(-1,255)).reshape(*a.shape[:-1],27)
            ce,err=loss(raw,desired)
            total=ce+err
            total.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            rate.step()
            costs.append(t.stack([ce.detach(),err.detach(),norm.detach()]))
        q=t.stack(costs).mean(0).cpu().numpy()
        assert np.isfinite(q).all()and q[-1]>0.
        log.append(dict(epoch=e+1,order=digest(ids),entropy=float(q[0]),dynamic=float(q[1]),grad=float(q[2])))
        if not test:
            save_torch(ck,dict(signature=info,weights=net.state_dict(),rate=rate.state_dict(),
                               optimizer=opt.state_dict(),log=log))
            print(mode,s,e+1,q,flush=True)
    if test:
        return net,mu,sd,unit,log
    assert rate.last_epoch==2048
    save_torch(f,dict(weights=net.state_dict(),center=mu.cpu(),scale=sd.cpu(),unit=unit.cpu()))
    write(r,dict(signature=info,model=sha(f),resume=sha(ck),updates=rate.last_epoch,records=log))


def freeze():
    registry={}
    logs=[]
    for seed in SEEDS:
        check=[]
        for mode in WAYS:
            f,ck,r=files(mode,seed)
            record=read(r)
            sig=record["signature"]
            assert record["resume"]==sha(ck)and record["model"]==sha(f)
            assert sig["source"]==source()and sig["prediction"]==sha(pred.LOCK)and sig["seen"]==sha(truth.FIT)
            assert sig["seed"]==seed and sig["way"]==mode
            a,b=[t.load(q,map_location="cpu",weights_only=True)for q in (ck,f)]
            assert all(t.equal(b["weights"][k],v)for k,v in a["weights"].items())
            assert all(int(v["step"])==2048 for v in a["optimizer"]["state"].values())
            assert a["rate"]["last_epoch"]==2048==record["updates"]
            check.append((sig["start"],tuple(row["order"]for row in record["records"])))
            registry[f.stem]=sha(r)
            for row in record["records"]:
                logs.append(dict(model=mode,seed=seed,**{k:v for k,v in row.items()if k!="order"}))
        assert len(set(check))==1
    export(R/"elastic_observe_curves.csv",logs)
    write(LOCK,dict(source=source(),weights=registry,steps=6*2048,forecast=sha(pred.LOCK),data=sha(truth.FIT)))


def load_net(mode,s):
    f,ck,r=files(mode,s)
    assert read(LOCK)["weights"][f.stem]==sha(r)and sha(f)==read(r)["model"]
    q=t.load(f,map_location="cpu",weights_only=True)
    net=network()
    net.load_state_dict(q["weights"])
    return net.cuda().eval(),q["center"].cuda(),q["scale"].cuda(),q["unit"].cuda()


def ensemble(mode):
    return [load_net(mode,s)for s in SEEDS]


@t.inference_mode()
def infer(nets,x):
    z=t.from_numpy(np.ascontiguousarray(x.reshape(-1,255))).cuda()
    raw=[]
    for net,mu,sd,unit in nets:
        values=[]
        for piece in z.split(4096):
            n=len(piece)
            a=fn.pad(piece,(0,0,0,4096-n))
            logits,delta=prediction(net(((a-mu)/sd).clamp(-8.,8.))[:n])
            values.append(t.cat((logits.softmax(-1),(delta*unit).flatten(1)),1))
        raw.append(t.cat(values).cpu().numpy())
    out=np.mean(raw,axis=0,dtype="d").reshape(*x.shape[:-1],27)
    return out[...,:3],out[...,3:].reshape(*x.shape[:-1],3,8)


def bins(p):
    return p.argmax(-1)*4+np.searchsorted(CONF,p.max(-1),side="right")


def channel(values):
    index=bins(values)
    hist=(index[...,None]==np.arange(12)).sum(0)
    assert hist.shape==(7,3,12)and (hist.sum(-1)==len(index)).all()
    conditional=(hist+.5)/(len(index)+6.)
    np.testing.assert_allclose(conditional.sum(-1),1.,rtol=0.,atol=1.e-12)
    return hist,conditional


def expand(prob):
    assert prob.shape[-1]==3
    return np.concatenate((prob[...,:2],prob[...,2:3]*np.array([.25,.25,.5])),-1)


def posterior(y,law):
    n,p,b=y.shape[:3]
    assert p==7
    conditional=law[np.arange(7)[None,:,None],:,bins(y)]
    mass=conditional*MASS
    weights=expand(mass/mass.sum(-1,keepdims=True))
    np.testing.assert_allclose(weights.sum(-1),1.,atol=1.e-13,rtol=0.)
    return weights


def calibrate():
    setup()
    results={}
    summary=[]
    for m in WAYS:
        nets=ensemble(m)
        z=[]
        for k in CAL:
            scores,_=infer(nets,design(data.get(k),pred.get(k,m),truth.prefix(k)))
            z.append(scores)
        h,p=channel(np.concatenate(z))
        results[m]=dict(histogram=h.tolist(),likelihood=p.tolist())
        marginal=(MASS[:,None]*p).sum(1)
        mi=(p*MASS[:,None]*np.log(p/marginal[:,None])).sum((1,2))
        err=1.-(p*MASS[:,None]).max(1).sum(-1)
        for j in range(7):
            summary.append(dict(model=m,prefix=j,parents=2048,nats=mi[j],error=err[j]))
    export(R/"elastic_channels.csv",summary)
    write(CALIBRATED,dict(source=source(),models=sha(LOCK),tables=results,prior=MASS.tolist(),
         bounds=CONF.tolist(),table=sha(R/"elastic_channels.csv")))


def likelihood(mode):
    f=read(CALIBRATED)
    assert f["models"]==sha(LOCK)and f["source"]==source()
    return np.asarray(f["tables"][mode]["likelihood"])


def pilot():
    checks=[]
    for m in WAYS:
        samples=[fit(m,6101,True)for i in range(2)]
        net,mu,sd,unit,a=samples[0]
        assert a==samples[1][-1]and all(t.equal(z,u)for z,u in zip(net.parameters(),samples[1][0].parameters()))
        q=pred.get(PILOT,m)
        v=data.get(PILOT)
        y=truth.prefix(PILOT)
        x=design(v,q,y)
        y1=y.copy()
        y1[:,:,1:]*=-5.
        changed=design(dict(v,options=3.*v["options"]),q,y1)
        np.testing.assert_array_equal(x[:,:,0],changed[:,:,0])
        weights=samples[0][:-1]
        p,res=infer([weights],x)
        p2,res2=infer([weights],changed)
        np.testing.assert_array_equal(p[:,:,0],p2[:,:,0])
        np.testing.assert_array_equal(res[:,:,0],res2[:,:,0])
        p3,res3=infer([weights],x[:,:,:1])
        np.testing.assert_array_equal(p[:,:,:1],p3)
        np.testing.assert_array_equal(res[:,:,:1],res3)
        _,law=channel(p)
        w=posterior(p,law)
        np.testing.assert_array_equal(w[...,2],w[...,3])
        np.testing.assert_array_equal(w[...,2]*2.,w[...,4])
        for j in range(7):
            np.testing.assert_allclose((law[j]*MASS[:,None]).sum(1),MASS,rtol=0.,atol=1.e-12)
        checks.append(dict(method=m,parents=len(p),independent=True,units=unit.cpu().tolist()))
    write(CHECK,dict(source=source(),checks=checks,truth=sha(truth.PROBE),prior=sha(pred.CHECK)))
    print(checks,flush=True)


def graph():
    keys=[]
    for seed in SEEDS:
        for m in WAYS:
            label=m+"_"+str(seed)
            keys.append(label)
            yield job(label,["elastic_observe39.py","fit",m,seed],files(m,seed),pool="gpu",sources=STATIC,
                   inputs=[CHECK,pred.LOCK,truth.FIT])
    yield job("seal",["elastic_observe39.py","freeze"],[LOCK,R/"elastic_observe_curves.csv"],
              sources=STATIC,deps=keys)
    yield job("channel",["elastic_observe39.py","calibrate"],[CALIBRATED,R/"elastic_channels.csv"],
               sources=STATIC,deps=["seal"],pool="gpu",inputs=[truth.FIT,pred.LOCK])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("elasticobserver",graph(),dict(cpu=1,gpu=3),reserve=24000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"fit":fit,"freeze":freeze,"calibrate":calibrate}[cmd](*sys.argv[2:])
