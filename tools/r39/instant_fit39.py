"""Train a held-state readout on the train split. Freeze before reading the dev targets."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from base39 import *
import torch as t
from torch import nn
import instant_data39 as d
from instant_data39 import ROOT,CHECK,HIST,R,SET,ALL,MODES,SCALE,PRIOR

BATCH=512
EPOCHS=24
WIDTH=64
LOCK=ROOT/"fit/locked.json"
PRED=ROOT/"held/locked.json"


def setup(seed=6101):
    t.manual_seed(seed)
    t.set_num_threads(1)
    t.backends.cudnn.benchmark=False
    t.backends.cudnn.deterministic=True
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.use_deterministic_algorithms(True)


def signature():
    return {**d.source(),**signed(__file__)}


def verify():
    p=read(CHECK)
    assert p["source"]==d.source() and p["prior"]==sha(HIST)
    assert len(p["limits"])==40 and max(p["limits"].values())<100


def slug(m,s):
    assert (m,s) in SET
    return m+"_"+str(s)


def files(m,s):
    base=ROOT/"fit"/slug(m,s)
    return [base.with_suffix(suf) for suf in (".pt",".csv",".json")]


def held(m,s):
    base=ROOT/"held"/slug(m,s)
    return [base.with_suffix(suf)for suf in (".npz",".json")]


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(8,WIDTH,batch_first=True)
        self.read=nn.Sequential(nn.Linear(WIDTH+29,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,12))

    def forward(self,h,x):
        z=self.gru(h)[1].squeeze(0)
        return self.read(t.cat((z,x),1))


def device(*arrays):
    return [t.from_numpy(a).to("cuda",dtype=t.float32)for a in arrays]


def train(m,s,small=False):
    assert m in MODES
    setup(s)
    h,z,anchor=d.views("train",m,small)
    y,aux=d.teacher("train",small)
    target=(y-anchor)/SCALE
    h,z,target,aux=device(h,z,target,aux/PRIOR)
    n=len(h)
    assert n==(5120 if small else 163840) and n%BATCH==0
    model=Observer().cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=True)
    schedule=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS*(163840//BATCH),eta_min=.0001)
    rng=t.Generator(device="cpu").manual_seed(s+390000)
    trace=[]
    for epoch in range(1,1+(1 if small else EPOCHS)):
        order=t.randperm(n,generator=rng)
        ident=digest(order.numpy())
        stats=[]
        for q in order.cuda().split(BATCH):
            opt.zero_grad(set_to_none=True)
            out=model(h[q],z[q])
            primary=(out[:,:4]-target[q]).square().mean(0)
            extra=(out[:,4:]-aux[q]).square().mean() if m=="project"else primary.new_zeros(())
            loss=primary.mean()+.2*extra
            loss.backward()
            norm=t.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            schedule.step()
            stats.append(t.cat([primary,extra[None],norm[None]]).detach())
        metrics=t.stack(stats).mean(0).cpu().numpy()
        assert np.isfinite(metrics).all()
        trace.append(dict(method=m,seed=s,epoch=epoch,updates=epoch*n//BATCH,order=ident,
            lr=opt.param_groups[0]["lr"],**dict(zip(("drive","load","current","shaft","auxiliary","gradient"),
                map(float,metrics),strict=True))))
        print(epoch,*np.round(metrics,6),flush=True)
    assert all(int(q['step'])==len(trace)*n//BATCH for q in opt.state.values())
    return {k:x.detach().cpu() for k,x in model.state_dict().items()},trace


def ridge_design(h,z):
    return np.column_stack([h.reshape(len(h),-1),z[:,:5]]).astype("d")


def linear(m):
    assert m in ("ridge","hold")
    setup()
    state={}
    loss=0.
    coef=0.
    if m=="ridge":
        h,z,base=d.views("train",m)
        y,_=d.teacher("train")
        x=ridge_design(h,z)
        center=x.mean(0)
        scale=np.maximum(.001,x.std(0))
        x-=center
        x/=scale
        label=(y-base)/SCALE
        bias=label.mean(0)
        coef=1.e-4
        gram=x.T@x
        fit=np.linalg.solve(gram+np.eye(len(gram))*(coef*len(x)),x.T@(label-bias))
        loss=float(np.mean((x@fit+bias-label)**2))
        state={k:t.from_numpy(q)for k,q in dict(center=center,scale=scale,fit=fit,bias=bias).items()}
    return state,[dict(method=m,ridge=coef,training_mse=loss if state else "")]


def fit(m,s):
    verify()
    state,trace=train(m,s)if m in MODES else linear(m)
    f,l,r=files(m,s)
    tmp=f.with_suffix(".part"+str(os.getpid()))
    t.save(state,tmp)
    tmp.replace(f)
    export(l,trace)
    write(r,dict(method=m,seed=s,support=sha(CHECK),source=signature(),model=sha(f),trace=sha(l),
             n=sum(q.numel()for q in state.values()),updates=trace[-1].get("updates",0)))


def verify_model(m,s):
    f,l,r=files(m,s)
    k=read(r)
    assert k["method"]==m and k["seed"]==s and k["model"]==sha(f)and k["trace"]==sha(l)
    assert k["support"]==sha(CHECK) and k["source"]==signature()
    return k


def freeze():
    verify()
    trace=[]
    models={}
    for m,s in SET:
        k=verify_model(m,s)
        models[slug(m,s)]=dict(n=k["n"],updates=k["updates"],stamp=sha(files(m,s)[-1]),model=k["model"])
        if m in MODES:
            rows=table(files(m,s)[1])
            assert k["updates"]==7680 and len(rows)==EPOCHS
            trace.extend(rows)
    for s in SEEDS:
        for j in range(1,EPOCHS+1):
            orders=[v["order"]for v in trace if int(v["seed"])==s and int(v["epoch"])==j]
            assert len(orders)==6 and len(set(orders))==1
    assert sum(v["updates"]for v in models.values())==138240
    export(R/"instant_epochs.csv",trace)
    write(LOCK,dict(models=models,source=signature(),support=sha(CHECK),epochs=sha(R/"instant_epochs.csv")))


def apply_predictor(m,state,h,z,base):
    if m=="hold":
        return base
    if m=="ridge":
        v={k:y.numpy()for k,y in state.items()}
        x=(ridge_design(h,z)-v["center"])/v["scale"]
        return base+SCALE*(x@v["fit"]+v["bias"])
    net=Observer().cuda()
    net.load_state_dict(state,strict=True)
    net.eval()
    with t.inference_mode():
        a,b=device(h,z)
        out=t.cat([net(x,y)[:,:4]for x,y in zip(a.split(BATCH),b.split(BATCH),strict=True)]).cpu().numpy()
    return base+SCALE*out


def infer(m,s):
    setup()
    item=read(LOCK)
    assert item["source"]==signature()
    verify_model(m,s)
    assert item["models"][slug(m,s)]["stamp"]==sha(files(m,s)[-1])
    state=t.load(files(m,s)[0],map_location="cpu",weights_only=True)
    out=apply_predictor(m,state,*d.views("dev",m))
    assert out.shape==(40960,4)
    p,r=held(m,s)
    save(p,estimated=out)
    write(r,dict(lock=sha(LOCK),estimate=sha(p),method=m,seed=s,source=signature()))


def read_pred(m,s):
    p,r=held(m,s)
    assert read(r)==dict(lock=sha(LOCK),estimate=sha(p),method=m,seed=s,source=signature())
    return load(p)["estimated"]


def bind():
    docs={}
    for m,s in SET:
        assert np.isfinite(read_pred(m,s)).all()
        docs[slug(m,s)]=sha(held(m,s)[1])
    write(PRED,dict(estimates=docs,source=signature(),models=sha(LOCK)))


def pilot():
    setup()
    x=d.shard("train",0)
    # Two identical runs. The same network and scales apply to all five views.
    f,a=train("weak",6101,True)
    g,b=train("weak",6101,True)
    assert a==b and all(t.equal(f[k],g[k])for k in f)
    spec=d.observe(x,"weak")
    y=apply_predictor("weak",f,*spec)
    rng=np.random.default_rng(49509)
    idx=rng.permutation(len(y))
    alt=apply_predictor("weak",f,*[q[idx]for q in spec])
    gap=float(abs(y[idx]-alt).max())
    assert gap<2.e-6
    check={k:q.copy()for k,q in x.items()}
    check["projections"][...,4,:]=np.nan
    check["history"][...,0,2]=np.nan
    np.testing.assert_array_equal(y,apply_predictor("weak",f,*d.observe(check,"weak")))
    h,c=train("project",6101,True)
    assert not all(t.equal(h[k],f[k]) for k in h)
    assert a[0]["order"]==c[0]["order"]
    v=dict(repeat=True,rows=len(y),permutation_max=gap,source=signature(),trained_steps=10,
           parameters=sum(q.numel()for q in f.values()),train=a[0],project=c[0])
    print(v["parameters"],gap,flush=True)
    write(ROOT/"proof/instant_pilot.json",v)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd in ("fit","infer"):
        (fit if cmd=="fit"else infer)(sys.argv[2],int(sys.argv[3]))
    else:
        {"pilot":pilot,"freeze":freeze,"bind":bind}[cmd]()
