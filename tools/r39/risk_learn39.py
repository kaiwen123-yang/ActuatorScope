"""Learn paired first-action outcomes from AB14 only. No calibration or new check outcomes enter fitting."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
from jobs39 import job,run
import torch as t
from torch import nn
from torch.nn import functional as fn
import risk_data39 as records
from risk_data39 import score,old,ROOT,R,TRAIN,DEV,EXAM,CONDITIONS,data,NAME
from prepare_learn39 import local,setup,save_torch

WEIGHTS=np.array([.5,.2,.1,.2])
METHODS=("full","bare")
EPOCHS,BATCH=48,64
CHECK=R/"risk_fit_pilot.json"
TRAINING=ROOT/"train/tables.json"
LOCK=ROOT/"model/fitted.json"
PREDICTED=ROOT/"decision/forecasts.json"
STATIC=[Path(v.__file__)for v in (records,score,old,data)]+[SRC/"prepare_learn39.py",CODE/"tools/r38/latent_train38.py"]
FIELDS=("Q","G","D","H","U","F")


def source():
    return {**records.source(),**signed(__file__,*STATIC)}


def consequences(price,plan,reply):
    u,q,g,bad,harm,_=score.actual_cost(price)
    # The future task is only known in the second-stage action. Before that, directions share a prefix.
    blocked=bad.all(4).any(3).mean(2)
    chosen=reply["selected"]
    masked=np.broadcast_to(plan["masked"][...,None],chosen.shape)
    groups=[]
    for v in (chosen,masked):
        grab=lambda a:np.take_along_axis(a,v[...,None],axis=4)[...,0]
        mean=lambda a:grab(a).mean((2,3))
        event=lambda a:grab(a).any(3).mean(2)
        obj=np.stack([mean(q),mean(g),event(bad),event(harm),mean(u),blocked],-1)
        assert (obj[...,2]>=blocked).all()
        groups.append(obj)
    return np.stack(groups,2)


def features(v,q,plan):
    n=len(v["cmd"])
    fields=np.column_stack((local(v),q["current"],v["options"][:,0]))
    pre=np.concatenate([np.broadcast_to(fields[:,None],(n,7,fields.shape[-1])),
                        np.broadcast_to(old.data.pulse(NAME)[None],(n,7,8))],-1)
    assert pre.shape==(n,7,83)
    level=q["cost"]
    gap=level-level[:,:1,:,:,:1]
    gap[...,0]*=-1.
    # Physical branch behavior, including worst predicted metric slack and all 17 candidate feedback offsets.
    unit=np.array([.07,.035,.07,.035,.07,.035,.07,.035])
    tight=(gap[...,1:]/unit).max(-1)
    slacks=tight.min(-1)
    viable=(tight<=1.e-7).mean(-1)
    utility=np.stack([plan["direct"],plan["informed"],plan["full"],
               plan["informed"]-plan["direct"],plan["full"]-plan["informed"]],-1)
    pools=[q["head"],q["end"],level[...,0,:],gap,tight,slacks,viable,utility]
    x=np.concatenate([pre,*[z.reshape(n,7,-1)for z in pools]],-1).astype("f")
    assert np.isfinite(x).all()and x.shape[-1]==924,x.shape
    return x


def files(k):
    f=ROOT/"train"/(k+".npz")
    return f,f.with_suffix(".json")


def labels(k):
    assert k in TRAIN
    q,plan=records.preview(k)
    x=features(data.get(k),q,plan)
    ys=[]
    for c in CONDITIONS:
        price=records.outcomes(k,c)
        actual=consequences(price,plan,records.response(k,c))
        ys.append(actual)
        table0=load(score.files(k,NAME,c)[0])["outcomes"]
        for j,m in enumerate(("active","direct")):
            for b,role in enumerate(("read","masked")):
                want=table0[score.METHODS[NAME].index(m+"_"+role),:,:5]
                got=actual[np.arange(len(actual)),plan["choice"][:,j],b][:,[4,0,1,2,3]]
                np.testing.assert_allclose(got,want,rtol=0.,atol=1.e-12)
    target=np.einsum("c,cnprk->nprk",WEIGHTS,np.stack(ys))
    a,r=files(k)
    save(a,x=x,y=target.astype("f"))
    write(r,dict(source=source(),old=sha(score.FINAL),group=k,result=sha(a)))


def inputs():
    meta={}
    for k in TRAIN:
        a,r=files(k)
        assert read(r)==dict(source=source(),old=sha(score.FINAL),group=k,result=sha(a))
        meta[k]=sha(r)
    write(TRAINING,dict(source=source(),weights=WEIGHTS.tolist(),items=meta))


def network():
    return nn.Sequential(nn.Linear(924,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,11))


def decode(out):
    # Five outputs for each role and a shared feasibility bound. Q/G/U are in mrad.
    roles=out[...,:10].reshape(*out.shape[:-1],2,5)
    common=out[...,10:].sigmoid().unsqueeze(-2).expand(*roles.shape[:-1],1)
    return t.cat((2.*roles[...,:2],roles[...,2:4].sigmoid(),2.*roles[...,4:5],common),-1)


def objective(out,truth):
    y=decode(out)
    e=(y-truth)/y.new_tensor([2.,2.,1.,1.,2.,1.])
    actions=e-e[:,:1]
    experiment=actions[:,:,0]-actions[:,:,1]
    response=e[:,:,0]-e[:,:,1]
    ce=fn.binary_cross_entropy_with_logits(out[...,:10].reshape(*y.shape[:-1],5)[...,2:4],truth[...,2:4])
    fe=fn.binary_cross_entropy_with_logits(out[...,10],truth[:,:,0,5])
    return e.square().mean()+actions.square().mean()+.5*experiment.square().mean()+.5*response.square().mean()+.3*(ce+fe)


def output(method,seed):
    f=ROOT/"model"/f"{method}_{seed}"
    return tuple(f.with_suffix(ext)for ext in (".pt",".resume",".json"))


def train_data(method,test=False):
    rows=[]
    for k in (TRAIN[:1]if test else TRAIN):
        a,r=files(k)
        if not test:
            assert read(TRAINING)["items"][k]==sha(r)
        assert read(r)["result"]==sha(a)
        rows.append(load(a))
    x,y=[t.from_numpy(np.concatenate([r[u]for r in rows])).cuda()for u in ("x","y")]
    if method=="bare":
        x[...,83:]=0.
    sd,mean=t.std_mean(x.flatten(0,1),0,correction=0)
    sd=sd.clamp_min(1.e-6)
    return ((x-mean)/sd).clamp(-8.,8.),y,mean,sd


def fit(method,s,test=False):
    s=int(s)
    setup(s)
    assert method in METHODS and s in SEEDS
    x,y,mean,sd=train_data(method,test)
    net=network().cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.003,fused=True)
    rate=t.optim.lr_scheduler.CosineAnnealingLR(opt,4096*EPOCHS//BATCH,eta_min=.0001)
    signature=dict(source=source(),inputs=sha(CHECK if test and CHECK.exists()else files(TRAIN[0])[1] if test else TRAINING),
      mode=method,seed=s,start=digest(np.concatenate([q.detach().cpu().numpy().ravel()for q in net.parameters()])))
    f,ck,r=output(method,s)
    rows=[]
    if not test and ck.exists():
        prior=t.load(ck,map_location="cpu",weights_only=True)
        assert prior["signature"]==signature
        net.load_state_dict(prior["weights"])
        rate.load_state_dict(prior["rate"])
        opt.load_state_dict(prior["opt"])
        rows=prior["rows"]
    for epoch in range(len(rows),2 if test else EPOCHS):
        order=np.random.default_rng([396810,s,epoch]).permutation(len(x))
        values=[]
        for idx in t.as_tensor(order,device=x.device).split(BATCH):
            a=x.index_select(0,idx)
            b=y.index_select(0,idx)
            opt.zero_grad(set_to_none=True)
            pred=net(a.flatten(0,1)).reshape(len(a),7,11)
            loss=objective(pred,b)
            loss.backward()
            g=nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
            opt.step()
            rate.step()
            values.append(t.stack((loss.detach(),g.detach())))
        avg=t.stack(values).mean(0).cpu().numpy()
        assert np.isfinite(avg).all()and avg[1]>0.
        rows.append(dict(epoch=epoch+1,order=digest(order),loss=float(avg[0]),grad=float(avg[1])))
        if not test and (epoch+1)%4==0:
            save_torch(ck,dict(signature=signature,weights=net.state_dict(),opt=opt.state_dict(),rate=rate.state_dict(),rows=rows))
            print(method,s,epoch+1,avg,flush=True)
    if test:
        return net,rows
    assert rate.last_epoch==3072
    save_torch(f,dict(model=net.state_dict(),mu=mean.cpu(),sd=sd.cpu()))
    write(r,dict(signature=signature,model=sha(f),resume=sha(ck),steps=3072,rows=rows))


def seal():
    entries={}
    report=[]
    for s in SEEDS:
        tracks=[]
        for m in METHODS:
            f,ck,r=output(m,s)
            h=read(r)
            a,b=[t.load(v,map_location="cpu",weights_only=True)for v in (ck,f)]
            assert h["signature"]["source"]==source()and h["signature"]["inputs"]==sha(TRAINING)
            assert sha(ck)==h["resume"] and sha(f)==h["model"]
            assert all(t.equal(b["model"][k],v)for k,v in a["weights"].items())
            assert all(int(v["step"])==3072 for v in a["opt"]["state"].values())
            assert a["rate"]["last_epoch"]==3072
            tracks.append((h["signature"]["start"],tuple(v["order"]for v in h["rows"])))
            entries[f.stem]=sha(r)
            for v in h["rows"]:
                report.append(dict(method=m,seed=s,epoch=v["epoch"],loss=v["loss"],grad=v["grad"]))
        assert len(set(tracks))==1
    export(R/"risk_epochs.csv",report)
    write(LOCK,dict(source=source(),inputs=sha(TRAINING),weights=entries,steps=18432))


@t.inference_mode()
def estimate(x,m):
    if m=="bare":
        x=x.copy()
        x[...,83:]=0.
    values=[]
    for s in SEEDS:
        f,_,r=output(m,s)
        assert read(LOCK)["weights"][f.stem]==sha(r) and read(r)["model"]==sha(f)
        q=t.load(f,map_location="cpu",weights_only=True)
        net=network()
        net.load_state_dict(q["model"])
        z=t.from_numpy(x)
        y=decode(net(((z-q["mu"])/q["sd"]).clamp(-8.,8.)))
        values.append(y.numpy())
    return np.mean(values,axis=0,dtype="d")


def estimates(k):
    t.set_num_threads(1)
    q,a=records.preview(k)
    x=features(data.get(k),q,a)
    f=ROOT/"decision"/(k+".npz")
    save(f,**{m:estimate(x,m)for m in METHODS})


def bind():
    write(PREDICTED,dict(source=source(),models=sha(LOCK),inputs=sha(records.FORECAST),
        files={k:sha(ROOT/"decision"/(k+".npz"))for k in (*DEV,*EXAM)}))


def pilot():
    # The first training table is built here as a regression fixture, not used to fit on any check result.
    labels(TRAIN[0])
    for method in METHODS:
        x,a=fit(method,6101,True)
        y,b=fit(method,6101,True)
        assert a==b and all(t.equal(z,u)for z,u in zip(x.parameters(),y.parameters()))
    write(CHECK,dict(source=source(),old=sha(score.FINAL),sample=sha(files(TRAIN[0])[1])))
    print("paired role, no feasibility, original and replayed outcomes agree",flush=True)


def graph():
    for k in TRAIN[1:]:
        yield job(k,["risk_learn39.py","labels",k],files(k),inputs=[CHECK,score.FINAL],sources=STATIC)
    yield job("inputs",["risk_learn39.py","inputs"],[TRAINING],deps=TRAIN[1:],
             inputs=[CHECK,*files(TRAIN[0])],sources=STATIC)
    keys=[]
    for s in SEEDS:
        for m in METHODS:
            label=m+"_"+str(s)
            keys.append(label)
            yield job(label,["risk_learn39.py","fit",m,s],output(m,s),deps=["inputs"],sources=STATIC,pool="gpu")
    yield job("seal",["risk_learn39.py","seal"],[LOCK,R/"risk_epochs.csv"],deps=keys,sources=STATIC)
    for k in (*DEV,*EXAM):
        yield job(k,["risk_learn39.py","estimates",k],[ROOT/"decision"/(k+".npz")],deps=["seal"],
              inputs=[records.FORECAST],sources=STATIC)
    yield job("bind",["risk_learn39.py","bind"],[PREDICTED],deps=[*DEV,*EXAM],sources=STATIC)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        assert read(CHECK)["source"]==source()
        run("riskpredict",graph(),dict(cpu=5,gpu=3),reserve=26000,check="--check"in sys.argv)
    else:
        {"pilot":pilot,"labels":labels,"inputs":inputs,"fit":fit,"seal":seal,"bind":bind,"estimates":estimates}[op](*sys.argv[2:])
