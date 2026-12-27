"""OMX. Shared joint efforts, pose-conditioned weighted inverse, and fixed-current-translation consistency."""
from base39 import *
from jobs39 import job,run
import torch as t
from torch import nn
import quiet39 as prior
import free_score39 as old
from quiet39 import old as geom,save_torch,UPDATES,SIZE,AXES,TRIALS,features,split

ROOT=OUT/"metric_force"
R=ROOT/"report"
R.mkdir(parents=True,exist_ok=True)
LOCK=ROOT/"locked.json"
CHECK=R/"metric_force_pilot.json"
NAMES=("plain","metric","shift","both","noquiet","notorque")
MAIN="both"
STATIC=[Path(q.__file__)for q in(prior,old,geom,geom.source,geom.old,geom.pair,geom.slopes)]
CASES=[(a,m,s)for s in SEEDS for a in AXES for m in NAMES]


def source():
    return dict(code={**geom.sign(),**signed(__file__,*STATIC)},data=sha(geom.source.WORK/"data.json"),
         split=sha(old.data.META),original=sha(prior.ROOT/"quiet_selection.json"),steps=UPDATES,batch=SIZE)


def solve(J,weight,tau):
    assert J.shape[1:]==(3,4)and weight.shape==tau.shape==J[:,0].shape
    W=J*weight[:,None,:]
    H=W@J.transpose(1,2)+.035**2*t.eye(3,dtype=J.dtype,device=J.device)
    return t.linalg.solve(H,(W@tau[...,None])).squeeze(2)


class Estimator(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in NAMES
        self.name=name
        self.base=geom.Scalar("both")
        self.adjust=name not in ("plain","shift")
        if self.adjust:
            self.metric=nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x,J,P):
        force,tau=self.base(x,P)
        if self.adjust:
            local=.5*(self.metric(x)+self.metric(-x)).squeeze(2).tanh()
            weight=(local-local.mean(1,keepdim=True)).exp()
            force=solve(J,weight,tau)
        else:
            weight=t.ones_like(tau)
        return force,tau,weight


def tensor(x):
    return t.from_numpy(np.ascontiguousarray(x,"f"))


def training_set(axis):
    train,tests,y,mean,std,x=split(axis)
    J=train["J"]
    tau=np.einsum("nca,nc->na",J,y)
    xi=features(train["x"])[...,0]-mean[...,0]
    coeff=geom.slopes.slope(xi,tau,np.ones((1,1)),True,True).item()
    assert abs(coeff)>.05
    J0=geom.source.jacobian(train["free"][:,-1,8:12])
    np.testing.assert_allclose(geom.source.inverse(train["free"][:,-1,8:12]),train["Pfree"],atol=1.e-11)
    weights=1./np.bincount(train["id"])[train["id"]]
    X=tensor(x)
    X0=tensor((features(train["free"])-mean)/std)
    return dict(X=X,X0=X0,J=tensor(J),J0=tensor(J0),P=tensor(train["P"]),P0=tensor(train["Pfree"]),
              T=tensor(tau),F=tensor(y),kappa=coeff,current_scale=float(std[0]),
              probability=weights/weights.sum(),loc=mean,scale=std),tests


def translate(x,j,force,scale):
    torque=(j.transpose(1,2)@force[...,None]).squeeze(-1)
    changed=x.clone()
    changed[...,0]+=torque/scale
    return changed,torque


def loss(net,b,ix,f):
    X,J,P=b["X"][ix],b["J"][ix],b["P"][ix]
    X0,J0,P0=b["X0"][ix],b["J0"][ix],b["P0"][ix]
    y,m,g=net(X.clamp(-8,8),J,P)
    cost=((y-b["F"][ix])/2.).square().mean()
    if net.name!="notorque":
        cost=cost+((m-b["T"][ix])/.3).square().mean()
    if net.name!="noquiet":
        free,m0,g0=net(X0.clamp(-8,8),J0,P0)
        cost=cost+4.*(free/2.).square().mean()
    if net.name in ("shift","both","notorque"):
        # A local response prior at fixed observed motion, never a claimed additional measurement.
        start=t.arange(len(ix))%2==0
        pick=lambda a,b:t.where(start.reshape(-1,*([1]*(a.ndim-1))),a,b)
        x,j,p=pick(X,X0),pick(J,J0),pick(P,P0)
        moved,tau=translate(x,j,f,b["kappa"]*b["current_scale"])
        corrected,mu,_=net(moved.clamp(-8,8),j,p)
        dt=mu-pick(m,m0)-tau
        df=corrected-pick(y,free)-(p@tau[...,None]).squeeze(2)
        cost=cost+.5*((dt/.3).square().mean()+(df/2.).square().mean())
    return cost


def files(axis,m,s):
    f=ROOT/f"{axis}_{m}_{s}"
    return tuple(f.with_suffix(a)for a in (".npz",".pt",".resume",".json"))


def initialize(s,name):
    t.manual_seed(s)
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    net=Estimator(name)
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    rate=t.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.0001)
    return net,opt,rate


def schedule(b,s,axis):
    idx=np.random.default_rng(s+ord(axis)).choice(len(b["F"]),size=(UPDATES,SIZE),p=b["probability"])
    rng=np.random.default_rng([395371,s,ord(axis)])
    x=rng.normal(size=(UPDATES,SIZE,3))
    x/=np.linalg.norm(x,axis=2,keepdims=True)
    x*=rng.choice([1.,3.],size=(*x.shape[:2],1))
    return t.from_numpy(idx),tensor(x)


def train(axis,name,seed):
    seed=int(seed)
    assert (axis,name,seed)in CASES
    b,tests=training_set(axis)
    picks,adds=schedule(b,seed,axis)
    net,opt,rate=initialize(seed,name)
    f,w,ck,r=files(axis,name,seed)
    start=digest(np.concatenate([x.detach().numpy().reshape(-1)for x in net.base.parameters()]))
    record=dict(source=source(),name=name,seed=seed,axis=axis,start=start,sequence=digest(picks.numpy()),
                  probes=digest(adds.numpy()),kappa=b["kappa"])
    trace=[]
    if ck.exists():
        saved=t.load(ck,map_location="cpu",weights_only=True)
        assert saved["record"]==record
        net.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        rate.load_state_dict(saved["rate"])
        trace=saved["trace"]
    for step in range(len(trace),UPDATES):
        opt.zero_grad(set_to_none=True)
        objective=loss(net,b,picks[step],adds[step])
        objective.backward()
        norm=t.nn.utils.clip_grad_norm_(net.parameters(),3.)
        assert t.isfinite(norm)and t.isfinite(objective)
        opt.step()
        rate.step()
        trace.append([float(objective.detach()),float(norm)])
        if (step+1)%200==0:
            save_torch(ck,dict(weights=net.state_dict(),rate=rate.state_dict(),optimizer=opt.state_dict(),
                   trace=trace,record=record))
            print(axis,name,seed,step+1,np.mean(trace[-200:],0),flush=True)
    assert rate.last_epoch==UPDATES and all(int(v["step"])==UPDATES for v in opt.state.values())
    net.eval()
    save_torch(w,dict(weights=net.state_dict(),center=tensor(b["loc"]),scale=tensor(b["scale"])))
    outputs={}
    with t.inference_mode():
        for tag,v in zip(TRIALS,tests,strict=True):
            for side,signal,jac in [("contact","x","P"),("reference","free","Pfree")]:
                a=tensor((features(v[signal])-b["loc"])/b["scale"]).clamp(-8,8)
                J=tensor(geom.source.jacobian(v[signal][:,-1,8:12]))
                p=tensor(v[jac])
                force,tau,metric=net(a,J,p)
                base=tag+"_"+side
                outputs[base]=force.numpy()
                outputs[base+"_tau"]=tau.numpy()
                outputs[base+"_weight"]=metric.numpy()
                assert abs(metric.log().mean(1)).max()<1.e-6
    if name=="plain":
        a,oldr,_=prior.names(axis,"p40",seed)
        assert sha(a)==read(oldr)["output"]
        for label,q in load(a).items():
            np.testing.assert_array_equal(q,outputs[label])
    save(f,**outputs)
    write(r,dict(record=record,output=sha(f),model=sha(w),resume=sha(ck),steps=len(trace),
          epochs=np.asarray(trace).reshape(6,200,2).mean(1).tolist()))


def seal():
    registry={}
    curves=[]
    for a in AXES:
        for s in SEEDS:
            meta=set()
            for m in NAMES:
                f,w,ck,r=files(a,m,s)
                q=read(r)
                spec=q["record"]
                assert spec["source"]==source()and [spec["name"],spec["axis"],spec["seed"]]==[m,a,s]
                assert q["steps"]==UPDATES and sha(f)==q["output"]and sha(w)==q["model"]and sha(ck)==q["resume"]
                model=t.load(w,map_location="cpu",weights_only=True)
                checkpoint=t.load(ck,map_location="cpu",weights_only=True)
                assert checkpoint["record"]==spec and checkpoint["rate"]["last_epoch"]==UPDATES
                assert all(t.equal(v,checkpoint["weights"][k])for k,v in model["weights"].items())
                meta.add((spec["start"],spec["sequence"],spec["probes"],spec["kappa"]))
                registry[f.stem]=sha(r)
                for j,(obj,grad)in enumerate(q["epochs"]):
                    curves.append(dict(axis=a,seed=s,model=m,step=200*(j+1),loss=obj,grad=grad,kappa=spec["kappa"]))
            assert len(meta)==1
    assert len(registry)==54
    export(R/"metric_force_training.csv",curves)
    write(LOCK,dict(source=source(),items=registry,updates=len(registry)*UPDATES,base_replays=9))


def pilot():
    rng=np.random.default_rng(395151)
    b,test=training_set("x")
    x,j,p=b["X"][:19].double().clamp(-8,8),b["J"][:19].double(),b["P"][:19].double()
    rot=t.tensor(np.linalg.qr(rng.normal(size=(3,3)))[0])
    errors={}
    net=initialize(SEEDS[0],"both")[0].double()
    y,m,g=net(x,j,p)
    val,opp,weights=net(-x,j,p)
    t.testing.assert_close(-y,val,atol=1.e-12,rtol=0.)
    t.testing.assert_close(-m,opp,atol=1.e-12,rtol=0.)
    t.testing.assert_close(g,weights,atol=1.e-12,rtol=0.)
    errors["rotation"]=float((solve(rot@j,g,m)-y@rot.T).detach().abs().max())
    errors["unit"]=float((solve(j,t.ones_like(g),m)-(p@m[...,None]).squeeze(2)).detach().abs().max())
    residual=(j@(g*(m-(j.transpose(1,2)@y[...,None]).squeeze(2)))[...,None]).squeeze(2)-.035**2*y
    errors["normal"]=float(residual.detach().abs().max())
    assert errors["rotation"]<1.e-10 and errors["unit"]<1.e-5 and errors["normal"]<1.e-10
    args=tuple(z[:3].clone().detach().requires_grad_()for z in (j,g,m))
    assert t.autograd.gradcheck(solve,args,eps=1.e-6,atol=1.e-5,rtol=1.e-4)
    q=split("x")[0]["x"][:19].copy()
    a=features(q)
    delta=rng.normal(size=(19,4))
    q[:,:,16:20]+=delta[:,None]
    v=features(q)
    np.testing.assert_allclose(v[...,0]-a[...,0],delta,atol=1.e-12,rtol=0.)
    errors["features"]=float(abs(v[...,1:]-a[...,1:]).max())
    assert errors["features"]<1.e-11
    ix,f=schedule(b,SEEDS[0],"x")
    tests={}
    for name in NAMES:
        outputs=[]
        for rep in range(2):
            model,opt,rate=initialize(SEEDS[0],name)
            for i in range(3):
                val=loss(model,b,ix[i],f[i])
                opt.zero_grad(set_to_none=True)
                val.backward()
                t.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()
                rate.step()
            outputs.append(digest(np.concatenate([x.detach().numpy().reshape(-1)for x in model.parameters()])))
        assert outputs[0]==outputs[1]
        tests[name]=outputs[0]
    write(CHECK,dict(source=source(),errors=errors,gradcheck=True,repeated=tests))
    print(errors,flush=True)


def graph():
    keys=[]
    for axis,m,s in CASES:
        name=f"{axis}_{m}_{s}"
        keys.append(name)
        yield job(name,["metric_force39.py","train",axis,m,s],files(axis,m,s),sources=STATIC,
                  inputs=[CHECK,prior.names(axis,"p40",s)[1],old.data.META])
    yield job("seal",["metric_force39.py","seal"],[LOCK,R/"metric_force_training.csv"],
              sources=STATIC,deps=keys)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="queue":
        assert read(CHECK)["source"]==source()
        run("metricforce",graph(),dict(cpu=int(os.getenv("AS_METRIC_CPU","5")),gpu=1),check="--check"in sys.argv)
    else:
        {"train":train,"pilot":pilot,"seal":seal}[op](*sys.argv[2:])
