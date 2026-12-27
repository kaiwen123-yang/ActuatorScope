"""Supervise pre- and post-observation values with the same parameters at both decision cuts."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
from jobs39 import job,run
import torch as t
from torch import nn
from torch.nn import functional as fn
import elastic_revise39 as revise
from elastic_revise39 import observer,pred,truth,data,plant,ROOT,R,PILOT,LEARN,TEST,setup
from elastic_observe39 import local,save_torch

NAMES=("arrival","static","nodiff","blind")
TYPES=(*NAMES,"collapse")
SCALE=5.
EPOCHS=16
BATCH=16
UNIT=106
WIDTH=136
LOCK=ROOT/"model/values.json"
CHECK=R/"elastic_value_pilot.json"
STATIC=[Path(x.__file__)for x in (revise,observer,pred,truth,plant,data)]+[CODE/"tools/r38/latent_train38.py"]
K=np.array([[1.,1.],[6.5,6.5],[0.,1.],[0.,6.5],[0.,0.]])


def source():
    return {**revise.source(),**signed(__file__,*STATIC)}


def parent(m):
    assert m in TYPES
    return "static"if m=="static"else"arrival"


def label(price):
    joint=plant.costs(price,"combined")
    angle=plant.costs(price,"angle")
    D=joint["bad"]
    assert np.array_equal(D,angle["bad"])
    F=np.broadcast_to(D.all(-1,keepdims=True),D.shape)
    target=np.stack([a[k]/SCALE for a in (joint,angle)for k in ("gain","qualified")]+
        [D,joint["harm"],angle["harm"],F],axis=-1).astype("f")
    assert target.shape==(len(price),7,2,5,17,8)
    assert not target[:,0,:,:,0].any()
    return target


def select_obs(posterior,case):
    # A single visit is used for all five hypotheses at evaluation. Training only has one label
    # per actual world, hence the matching recorded visit selects the corresponding feature row.
    state,price=posterior["state"],posterior["price"]
    assert state.shape[2:]==(3,3,8) and price.shape[2:]==(3,2,5,17,11)
    if case=="teach":
        state=np.stack([state[:,:,j,j]for j in plant.CACHED],2)
        price=np.stack([price[:,:,j,:,w]for w,j in enumerate(plant.CACHED)],3)
    else:
        assert case in (0,1,2)
        state=state[:,:,case][:,:,plant.CACHED]
        price=price[:,:,case]
    return state,price


def features(v,q,m,post=None,case=None,collapse=None):
    # Parent, preparation, possible direction, future mechanism, feedback option, channel.
    n=len(v["cmd"])
    assert m in TYPES
    if post is None:
        assert case is None
        state=q["state"][:,:,plant.CACHED,:8]
        price=q["price"]
    else:
        state,price=select_obs(post,case)
    assert state.shape==(n,7,5,8)and price.shape==(n,7,2,5,17,11)
    root=np.column_stack((local(v),q["now"]))
    offset=plant.schedule(v["options"],"large")
    flag=np.full((1,1,1,1,1,1),float(post is not None),"f")
    pre=[root[:,None,None,None,None],v["options"][:,None,:,None,None],
           plant.PULSE[None,:,None,None,None],offset[:,None,:,None],K[None,None,None,:,None],flag]
    base=q["price"][:,:1,:,:,:1]
    gap=price-base
    gap[...,0]*=-1.
    gap[...,9:]*=-1.
    extra=[state[:,:,None,:,None],price,gap]
    out=np.empty((n,7,2,5,17,WIDTH),"f")
    i=0
    for x in (*pre,*extra):
        j=i+x.shape[-1]
        out[...,i:j]=x
        i=j
    assert i==WIDTH and np.isfinite(out).all()
    if m=="blind":
        out[...,UNIT:]=0.
    if m=="collapse":
        assert collapse is not None and collapse.shape==(n,7,5)
        # Same physical simulations, replace the conditional features by their probability average.
        lin=out[...,103:]
        avg=np.einsum("npdwij,npw->npdij",lin,collapse.astype("f"))
        out[...,103:]=avg[:,:,:,None]
        np.testing.assert_array_equal(out[:,:,:,0],out[:,:,:,4])
    return out


def slice_group(v,ix):
    return {k:x[ix]for k,x in v.items()}


def pull(k,m):
    assert k in (*LEARN,PILOT)
    v=data.get(k)
    q=pred.get(k,parent(m))
    post=revise.get(k,"nominal",parent(m))
    return v,q,post,label(truth.readout(k))


def dataset(m,test=False):
    keys=[PILOT]if test else LEARN
    n=64 if test else 4096
    x=t.empty((n,2,7,2,5,17,WIDTH),device="cuda")
    y=t.empty((n,7,2,5,17,8),device="cuda")
    offset=0
    for k in keys:
        v,q,post,gold=pull(k,m)
        y[offset:offset+len(gold)].copy_(t.from_numpy(gold))
        for start in range(0,len(gold),64):
            ix=slice(start,start+64)
            past,old,update=(slice_group(a,ix)for a in (v,q,post))
            a=features(past,old,m)
            b=features(past,old,m,update,"teach")
            x[offset+start:offset+start+len(a)].copy_(t.from_numpy(np.stack([a,b],1)))
        offset+=len(gold)
        print("data",m,k,offset,flush=True)
    assert offset==n
    sd,mean=t.std_mean(x.view(-1,WIDTH),dim=0,correction=0)
    sd=sd.clamp_min(1.e-6)
    x.sub_(mean).div_(sd).clamp_(-8.,8.)
    assert t.isfinite(mean).all()and t.isfinite(sd).all()
    return x,y,mean,sd


def build():
    return nn.Sequential(nn.Linear(WIDTH,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,8))


def objective(m,raw,y):
    # First two axes of raw: parent, prediction cut. Differences always stay within the same parent and cut.
    gold=y[:,None].expand_as(raw)
    delta=raw[...,:4]-gold[...,:4]
    actions=delta-delta[...,:1,:]
    ce=fn.binary_cross_entropy_with_logits(raw[...,4:],gold[...,4:])
    cost=2.*delta.square().mean()+2.*ce+.25*actions.square().mean()
    if m!="nodiff":
        # Average over all pairs of mechanisms, exactly twice the population variance.
        center=actions.mean(4,keepdim=True)
        cost=cost+.5*(actions-center).square().mean()
    return cost


def files(m,s):
    f=ROOT/"model"/f"value_{m}_{s}"
    return tuple(f.with_suffix(ext)for ext in (".pt",".resume",".json"))


def train_one(m,s,ds,test=False):
    setup(s)
    x,y,mean,sd=ds
    net=build().cuda()
    f,ck,r=files(m,s)
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003,fused=True)
    rate=t.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS*(4096//BATCH),eta_min=.0001)
    signature=dict(source=source(),method=m,seed=s,inputs=sha(pred.LOCK),post=sha(revise.LEARNED),
          labels=sha(truth.LABEL),start=digest(np.concatenate([p.detach().cpu().numpy().ravel()for p in net.parameters()])))
    rows=[]
    if not test and ck.exists():
        z=t.load(ck,map_location="cpu",weights_only=True)
        assert z["signature"]==signature
        net.load_state_dict(z["model"])
        opt.load_state_dict(z["opt"])
        rate.load_state_dict(z["rate"])
        rows=z["rows"]
    for epoch in range(len(rows),2 if test else EPOCHS):
        ids=np.random.default_rng([396971,s,epoch]).permutation(len(x))
        track=[]
        for ix in t.as_tensor(ids,device=x.device).split(BATCH):
            a=x.index_select(0,ix)
            b=y.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            out=net(a.reshape(-1,WIDTH)).reshape(*a.shape[:-1],8)
            loss=objective(m,out,b)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            rate.step()
            track.append(t.stack((loss.detach(),norm.detach())))
        vals=t.stack(track).mean(0).cpu().numpy()
        assert np.isfinite(vals).all() and vals[1]>0.
        rows.append(dict(epoch=epoch+1,order=digest(ids),loss=float(vals[0]),grad=float(vals[1])))
        if not test:
            save_torch(ck,dict(signature=signature,model=net.state_dict(),opt=opt.state_dict(),rate=rate.state_dict(),rows=rows))
            print(m,s,epoch+1,vals,flush=True)
    if test:
        return net,rows
    assert rate.last_epoch==4096
    save_torch(f,dict(weights=net.state_dict(),mu=mean.cpu(),sd=sd.cpu()))
    write(r,dict(signature=signature,model=sha(f),resume=sha(ck),updates=4096,records=rows))


def train(m):
    setup()
    assert m in NAMES
    x=dataset(m)
    for s in SEEDS:
        train_one(m,s,x)


def freeze():
    regs={}
    curves=[]
    for s in SEEDS:
        orders=[]
        for m in NAMES:
            f,ck,r=files(m,s)
            item=read(r)
            a,b=[t.load(v,map_location="cpu",weights_only=True)for v in (ck,f)]
            sig=item["signature"]
            assert sig==a["signature"] and sig["source"]==source() and sig["method"]==m and sig["seed"]==s
            assert sig["inputs"]==sha(pred.LOCK)and sig["post"]==sha(revise.LEARNED)and sig["labels"]==sha(truth.LABEL)
            assert item["model"]==sha(f)and item["resume"]==sha(ck)
            assert all(int(v["step"])==4096 for v in a["opt"]["state"].values())
            assert all(t.equal(b["weights"][k],v)for k,v in a["model"].items())
            assert a["rate"]["last_epoch"]==4096==item["updates"]
            orders.append((sig["start"],tuple(r0["order"]for r0 in item["records"])))
            regs[f.stem]=sha(r)
            for row in item["records"]:
                curves.append(dict(model=m,seed=s,epoch=row["epoch"],loss=row["loss"],grad=row["grad"]))
        assert len(set(orders))==1
    export(R/"elastic_value_curves.csv",curves)
    write(LOCK,dict(source=source(),models=regs,pre=sha(pred.LOCK),post=sha(revise.LEARNED),updates=49152))


def ensemble(m):
    out=[]
    for s in SEEDS:
        f,_,r=files("arrival"if m=="collapse"else m,s)
        assert read(LOCK)["models"][f.stem]==sha(r) and read(r)["model"]==sha(f)
        a=t.load(f,map_location="cpu",weights_only=True)
        net=build()
        net.load_state_dict(a["weights"])
        out.append((net.cuda().eval(),a["mu"].cuda(),a["sd"].cuda()))
    return out


@t.inference_mode()
def infer(nets,features0):
    x=t.from_numpy(np.ascontiguousarray(features0.reshape(-1,WIDTH))).cuda()
    rows=[]
    for net,mu,sd in nets:
        raw=[]
        for a in x.split(8192):
            size=len(a)
            b=fn.pad(a,(0,0,0,8192-size))
            result=net(((b-mu)/sd).clamp(-8.,8.))[:size]
            raw.append(t.cat([SCALE*result[:,:4],result[:,4:].sigmoid()],-1))
        rows.append(t.cat(raw).cpu().numpy())
    values=np.mean(rows,axis=0,dtype="d").reshape(*features0.shape[:-1],8)
    values[:,0,:,:,0]=0.
    assert np.isfinite(values).all()
    return values


def pilot():
    setup()
    v,q,z,y=pull(PILOT,"arrival")
    a=features(v,q,"arrival")
    b=features(v,q,"arrival",z,"teach")
    assert not a[...,105].any()and (b[...,105]==1.).all()
    c=features(v,q,"blind")
    np.testing.assert_array_equal(c[...,:UNIT],a[...,:UNIT])
    assert not c[...,UNIT:].any()
    for visit in range(3):
        q1=features(v,q,"arrival",z,visit)
        for j,w in enumerate(plant.CACHED):
            if w==visit:
                np.testing.assert_array_equal(b[:,:,:,j],q1[:,:,:,j])
        q2=features(v,q,"collapse",z,visit,z["posterior"][:,:,visit])
        assert q2.shape==b.shape
    results=[]
    for m in NAMES:
        ds=dataset(m,True)
        net,records=train_one(m,6101,ds,True)
        second,repeat=train_one(m,6101,ds,True)
        assert records==repeat and all(t.equal(u,v)for u,v in zip(net.parameters(),second.parameters()))
        out=infer([(net,ds[2],ds[3])],a)
        assert out.shape==y.shape and not out[:,0,:,:,0].any()
        results.append(dict(model=m,epochs=len(records),last=records[-1]["loss"]))
    write(CHECK,dict(source=source(),models=results,paired=True,collapsed=True,baseline=True))
    print(results,flush=True)


def graph():
    for m in NAMES:
        yield job(m,["elastic_learn39.py","train",m],[f for s in SEEDS for f in files(m,s)],
               inputs=[CHECK,pred.LOCK,revise.LEARNED,truth.LABEL],sources=STATIC,pool="gpu")
    yield job("seal",["elastic_learn39.py","freeze"],[LOCK,R/"elastic_value_curves.csv"],
          sources=STATIC,deps=NAMES)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="queue":
        assert read(CHECK)["source"]==source()
        run("elasticvalue",graph(),dict(cpu=1,gpu=3),reserve=31500,check="--check"in sys.argv)
    else:
        {"train":train,"pilot":pilot,"freeze":freeze}[cmd](*sys.argv[2:])
