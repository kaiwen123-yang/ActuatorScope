"""Force vs generalized-effort training on public NAD development folds, all signals causal."""
from base39 import *
import torch as t
from torch import nn
import force38 as source
import force_offset38 as old
import force_pair38 as pair
import force_oof38 as slopes
from timing_records38 import ridge
from latent_train38 import save_torch

R=OUT/"omx"
R.mkdir(exist_ok=True)
WIDTH=10
VARIANTS=("task","torque","both","direct")
AXES="xyz"
TRIALS=("training_oof","validation")
SIZE=512
UPDATES=1200


def part(which):
    p=source.WORK/("seen_"+which+".npz")
    assert sha(p)==read(source.WORK/"data.json")["files"][p.name]["sha"]
    d=load(p,"ref","rec","x","J","P")
    x,base=pair.paired(d)
    ref=d["ref"]
    names=read(source.WORK/"data.json")["files"][p.name]["directions"]
    ids=d["rec"][~ref]
    dirs=np.array([names[j]for j in ids])
    return dict(x=x,free=base,J=d["J"][~ref],P=d["P"][~ref],Pfree=d["P"][ref],id=ids,
                axis=np.array([k[6]for k in dirs]),direction=dirs)


def target(which):
    d=source.block("seen",which)
    return d["y"][~d["ref"]]


def subset(a,mask):
    return {k:x[mask]for k,x in a.items()}


def features(x):
    assert x.shape[1:]==(12,32)
    # All rows are samples at or before the estimation time. No force or direction here.
    u,q,v,i=x[...,:4],x[...,8:12],x[...,12:16],x[...,16:20]
    dx,du=x[...,24:28],x[...,4:8]
    f=old.weighted
    z=np.zeros((len(x),4))
    for j in range(12):
        step=dx[:,j]
        z=z*np.exp(-abs(step)/.008-.05)+np.tanh(step/.008)
    return np.stack([f(i),f(u-q),f(v),f(dx),f(du),i[:,-1]-f(i),(u-q)[:,-1]-f(u-q),
        f(i)-i[:,:3].mean(1),f(u-q)-(u-q)[:,:3].mean(1),z],-1)


def inverse(P,tau):
    return np.einsum("nca,na->nc",P,tau)


def fit_shared(X,J,P,F,objective):
    A=[];b=[]
    if objective in ("torque","both"):
        A.append(X.reshape(-1,X.shape[-1])/.3)
        b.append(np.einsum("nca,nc->na",J,F).reshape(-1)/.3)
    if objective in ("task","both"):
        A.append((P@X).reshape(-1,X.shape[-1])/2.)
        b.append(F.reshape(-1)/2.)
    design,z=np.vstack(A),np.concatenate(b)
    gram=design.T@design
    penalty=np.diag(np.diag(gram).clip(1.e-9))*.02
    return np.linalg.solve(gram+penalty,design.T@z)


def split(axis):
    a,b=part("train"),part("validation")
    keep=a["axis"]!=axis
    tr=subset(a,keep)
    tests=[subset(a,~keep),subset(b,b["axis"]==axis)]
    assert len(set(tr["id"]))==32 and [len(set(v["id"]))for v in tests]==[16,2]
    assert not set(tr["id"])&set(tests[0]["id"])
    y=target("train")[keep,0]
    # Training folds determine both offset and scale. No evaluation reference is subtracted in main models.
    loc=features(tr["free"]).mean(0)
    scale=np.sqrt(np.mean((features(tr["x"])-loc)**2,axis=(0,1))).clip(1.e-5)
    def input0(v):
        return (features(v["x"])-loc)/scale
    a0=input0(tr)
    return tr,tests,y,loc,scale,a0


def files(axis,m,s):
    q=R/f"{axis}_{m}_{s}"
    return [q.with_suffix(".npz"),q.with_suffix(".json")]+([q.with_suffix(".pt")]if s else [])


def sign():
    return signed(__file__,source.__file__,old.__file__,slopes.__file__,pair.__file__,SRC/"base39.py")


def flatten(x):
    return x.reshape(len(x),-1)


def equation(axis):
    tr,tests,y,loc,scale,a=split(axis)
    J=tr["J"]
    tau=np.einsum("nca,nc->na",J,y)
    angles=np.array([[0.,-1,0],[1,0,0],[0,0,1.]])
    scores={}
    checks=[]
    panel={"i":a[:,:,:1],"ie":a[:,:,:2],"history":a}
    for tag,v in zip(TRIALS,tests,strict=True):
        for role in ("contact","reference"):
            p=v["P"]if role=="contact"else v["Pfree"]
            x=features(v["x" if role=="contact"else "free"])
            b=(x-loc)/scale
            out=dict(zero=np.zeros((len(p),3)),unrestricted=ridge(flatten(a),y,flatten(b),.02))
            current=features(tr["x"])[...,0]
            for k,l,h in [("raw",current,x[...,0]),("free_mean",current-loc[...,0],x[...,0]-loc[...,0])]:
                out[k]=inverse(p,slopes.slope(l,tau,h,True,True))
            if role=="contact":
                matched=features(tr["free"])[...,0]
                out["matched"]=inverse(p,slopes.slope(current-matched,tau,x[...,0]-features(v["free"])[...,0],True,True))
            for scope,local in panel.items():
                for obj in ("torque","task","both"):
                    beta=fit_shared(local,J,tr["P"],y,obj)
                    t0=b[:,:,:len(beta)]@beta
                    out[scope+"_"+obj]=inverse(p,t0)
                    # An orthonormal change of coordinates must rotate the force and leave the fitted slope.
                    alt=fit_shared(local,angles@J,angles@tr["P"],y@angles.T,obj)
                    checks.append(float(abs(alt-beta).max()))
                    checks.append(float(abs(inverse(angles@p,t0)-out[scope+"_"+obj]@angles.T).max()))
            np.testing.assert_allclose(out["i_torque"],out["free_mean"],atol=5.e-9,rtol=2.e-7)
            for name,g in out.items():
                scores[tag+"_"+role+"_"+name]=g
    f,r=files(axis,"matrix",0)
    save(f,**scores)
    assert max(checks)<1.e-10
    write(r,dict(source=sign(),max_rotation_gap=max(checks),data=sha(source.WORK/"data.json"),pred=sha(f)))
    print(axis,len(scores),max(checks),flush=True)


class Scalar(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.direct=method=="direct"
        self.f=(nn.Sequential(nn.Linear(4*WIDTH,40),nn.SiLU(),nn.Linear(40,32),nn.SiLU(),nn.Linear(32,3))
          if self.direct else nn.Sequential(nn.Linear(WIDTH,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1)))

    def forward(self,x,P):
        if self.direct:
            return self.f(x.flatten(1)),None
        torque=.15*(self.f(x)-self.f(-x))
        return (P@torque).squeeze(2),torque.squeeze(2)


def fit(axis,method,seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.use_deterministic_algorithms(True)
    tr,tests,y,loc,scale,a=split(axis)
    net=Scalar(method)
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    step=t.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.0001)
    make=lambda x:t.from_numpy(np.ascontiguousarray(x,"f"))
    tau=np.einsum("nca,nc->na",tr["J"],y)
    X=make(a).clamp(-8,8)
    F=make(y)
    T=make(tau)
    P=make(tr["P"])
    rng=np.random.default_rng(seed+ord(axis))
    weights=1./np.bincount(tr["id"])[tr["id"]]
    schedule=rng.choice(len(X),size=(UPDATES,SIZE),p=weights/weights.sum())
    losses=[]
    for j,iv in enumerate(t.from_numpy(schedule)):
        opt.zero_grad(set_to_none=True)
        force,torque=net(X[iv],P[iv])
        task=((force-F[iv])/2.).square().mean()
        if method=="direct":
            value=task
        else:
            auxiliary=((torque-T[iv])/.3).square().mean()
            value=dict(task=task,torque=auxiliary,both=task+auxiliary)[method]
        value.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        step.step()
        if (j+1)%200==0:
            losses.append(float(value.detach()))
    net.eval()
    f,r,w=files(axis,method,seed)
    save_torch(w,net.state_dict())
    value={}
    with t.inference_mode():
        if method!="direct":
            assert not net(0.*X[:100],P[:100])[0].count_nonzero()
            q=net(-X[:100],P[:100])[0]+net(X[:100],P[:100])[0]
            assert not q.abs().max()
        for tag,v in zip(TRIALS,tests,strict=True):
            for side,sig,jac in [("contact","x","P"),("reference","free","Pfree")]:
                obs=make((features(v[sig])-loc)/scale).clamp(-8,8)
                projected=make(v[jac])
                guess=net(obs,projected)[0]
                value[tag+"_"+side+"_nn_"+method]=guess.numpy()
    save(f,**value)
    write(r,dict(source=sign(),input=sha(source.WORK/"data.json"),seed=seed,axis=axis,model=method,epoch_losses=losses,
          updates=UPDATES,train_records=32,weights=sha(w),pred=sha(f),parameters=sum(q.numel()for q in net.parameters())))
    print(axis,method,seed,losses[-1],flush=True)


def tasks():
    return [(a,m,s)for a in AXES for m in ("matrix",*VARIANTS)for s in ((0,)if m=="matrix"else SEEDS)]


def lock():
    ledger={}
    for a,m,s in tasks():
        f,r,*w=files(a,m,s)
        rec=read(r)
        assert rec["source"]==sign() and rec["pred"]==sha(f)
        if s:
            assert sha(w[0])==rec["weights"]
        ledger[f.stem]=sha(r)
    write(R/"locked.json",ledger)
    print("locked",len(ledger))


if __name__=="__main__":
    axis=sys.argv[1]
    if axis=="lock":
        lock()
    elif sys.argv[2]=="matrix":
        equation(axis)
    else:
        fit(axis,sys.argv[2],int(sys.argv[3]))
