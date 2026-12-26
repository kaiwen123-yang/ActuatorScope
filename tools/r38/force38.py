"""Offline contact-force adaptation. Each time index can see only joint telemetry through that index."""
import os
import sys
import time
import numpy as np
import torch as t
from torch import nn

from core38 import D, SRC, SEEDS, read, sha, save, load, signed, write
from records38 import STORE, check_public, force_sensor, export_csv

WORK = STORE/"force"
WORK.mkdir(exist_ok=True)
FOLDS = ("seen","x","y","z")
MODES = ("direct","virtual","position")
STEPS = (0,1,6)
EPOCHS = 24
BATCH = 512


def endpoint(q):
    a,b,c,d = q.T
    r = .024*np.cos(b)+.128*np.sin(b)+.124*np.cos(b+c)+.14*np.cos(b+c+d)
    z = .128*np.cos(b)-.024*np.sin(b)-.124*np.sin(b+c)-.14*np.sin(b+c+d)
    return np.stack([.012+r*np.cos(a),r*np.sin(a),.0765+z],1)


def jacobian(q):
    """Translational Jacobian of the published nominal target point, in the base frame."""
    a,b,c,d = q.T
    C,S = np.cos(a),np.sin(a)
    r1,z1 = .024*np.cos(b)+.128*np.sin(b), .128*np.cos(b)-.024*np.sin(b)
    r2,z2 = .124*np.cos(b+c),-.124*np.sin(b+c)
    r3,z3 = .14*np.cos(b+c+d),-.14*np.sin(b+c+d)
    r = r1+r2+r3
    first = np.stack([-r*S,r*C,np.zeros_like(a)],1)
    def col(dr,dz):
        return np.stack((dr*C,dr*S,dz),1)
    return np.stack((first,col(z1+z2+z3,-r),col(z2+z3,-r2-r3),col(z3,-r3)),axis=2)


def inverse(q):
    J = jacobian(q)
    return np.linalg.solve(J@J.transpose(0,2,1)+.035**2*np.eye(3),J)


def history(entry):
    q,u,v,i = (entry[k]for k in ("q","u","v","current"))
    idx = np.arange(11,len(q)-max(STEPS))
    cuts = idx[:,None]+np.arange(-11,1)
    a,b,c,d = [z[cuts] for z in (u,q,v,i)]
    dx = lambda w:np.diff(w,axis=1,prepend=w[:,:1])
    seq = np.concatenate([a,dx(a),b,c,d,a-b,dx(b),dx(d)],2)
    assert np.isfinite(seq).all()
    return seq,idx


def select(entries,fold,part):
    return [v for v in entries if v["part"]==part and
        (fold=="seen" or ((v["axis"]!=fold) if part=="train" else (v["axis"]==fold)))]


def pack(entries,part):
    data = []
    for e in entries:
        seq,idx = history(e)
        J = jacobian(e["q"][idx])
        inv = inverse(e["q"][idx])
        isref = np.full(len(idx),e["ref"],bool)
        # Zero for matched non-contact training is a design prior, not an F/T reading.
        force = np.zeros((len(idx),3,3)) if e["ref"] else e["force"][idx[:,None]+np.array(STEPS)]
        data.append((seq,inv,force,isref,J))
    x,p,y,ref,J = [np.concatenate(k)for k in zip(*data)]
    rec = np.repeat(np.arange(len(entries)),[len(v[0])for v in data])
    return dict(x=x,P=p,y=y,ref=ref,J=J,rec=rec)


def prepare():
    entries = force_sensor(check_public())
    test = np.concatenate([v["q"][:25] for v in entries if v["part"]=="train"])
    delta = 1e-6*np.eye(4)
    fd = np.stack([(endpoint(test+a)-endpoint(test-a))/2e-6 for a in delta],2)
    err = abs(fd-jacobian(test)).max()
    assert err<1e-8
    check = entries[0]
    x,idx = history(check)
    cut = idx[len(idx)//2]
    split = {k:v.copy()if isinstance(v,np.ndarray)else v for k,v in check.items()}
    for k in ("q","u","current","v"):
        split[k][cut+1:] *= -3.
    split["force"] = None
    np.testing.assert_array_equal(x[idx<=cut],history(split)[0][idx<=cut])
    meta = dict(source=signed(__file__),jacobian_test=len(test),error_m_rad=float(err),files={})
    for fold in FOLDS:
        for part in ("train","validation"):
            chosen = select(entries,fold,part)
            z = pack(chosen,part)
            p = WORK/f"{fold}_{part}.npz"
            save(p,**z)
            meta["files"][p.name] = dict(sha=sha(p),records=len(chosen),windows=len(z["x"]),
                                    measured=int((~z["ref"]).sum()),directions=[v["direction"] for v in chosen])
            print(fold,part,len(chosen),len(z["x"]),flush=True)
    write(WORK/"data.json",meta)


def block(fold,part,labels=True):
    p = WORK/f"{fold}_{part}.npz"
    m = read(WORK/"data.json")["files"][p.name]
    assert sha(p)==m["sha"]
    return load(p) if labels else load(p,"x","P","J")


def ridge(x,y,z,l=.01):
    center = x.mean(0)
    scale = x.std(0).clip(1e-5)
    a = (x-center)/scale
    b = y.reshape(len(y),-1)
    mean = b.mean(0)
    M = np.linalg.solve(a.T@a+l*len(a)*np.eye(a.shape[1]),a.T@(b-mean))
    return (((z-center)/scale)@M+mean).reshape((len(z),*y.shape[1:]))


def baseline(fold):
    train,test = block(fold,"train"),block(fold,"validation",False)
    a,b = train["x"],test["x"]
    F = train["y"]
    fit = lambda x,y:ridge(x.reshape(len(x),-1),F,y.reshape(len(y),-1))
    out = dict(zero=np.zeros((len(b),3,3)),
               command=fit(a[...,:8],b[...,:8]),
               sensors=fit(a[...,8:20],b[...,8:20]),
               full=fit(a,b),current=fit(a[:,-1,16:20],b[:,-1,16:20]))
    # Same-window Jacobian for all forecast lengths. Never query a future pose.
    tau = np.einsum("bci,bhc->bhi",train["J"],F)
    encoded = ridge(a.reshape(len(a),-1),tau,b.reshape(len(b),-1))
    out["moment"] = np.einsum("bij,bhj->bhi",test["P"],encoded)
    # Estimate free-motion current from no-contact training only. No force reading used as a feature.
    ix = train["ref"]
    design = lambda x:np.column_stack([x[:,-1,8:16],x[:,-1,20:24],x[:,-3:,12:16].mean(1)])
    def resid(x):
        return x[:,-1,16:20]-ridge(design(a[ix]),a[ix,-1,16:20],design(x))
    current,res = resid(a),resid(b)
    gains = (current*tau[:,0]).sum(0)/((current**2).sum(0)+1.e-6)
    force = np.einsum("bij,bj->bi",test["P"],gains*res)
    out["equilibrium"] = np.repeat(force[:,None],3,1)
    save(WORK/f"base_{fold}.npz",**out)


class CausalReadout(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.method = method
        self.cell = nn.GRU(32,64,2,batch_first=True)
        self.head = nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,12))

    def forward(self,x,P):
        if self.method=="position":
            x = t.cat([x[...,:16],t.zeros_like(x[...,16:20]),x[...,20:28],t.zeros_like(x[...,28:])],-1)
        y = self.head(self.cell(x)[1][-1]).reshape(-1,3,4)
        if self.method=="virtual":
            tau = .25*y
            return tau@P.transpose(-1,-2),tau
        return y[...,:3],None


def fit(fold,method,seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    t.cuda.set_per_process_memory_fraction(.025)
    version = dict(code=signed(__file__),data=sha(WORK/"data.json"),epochs=EPOCHS,
                   batch=BATCH,method=method,fold=fold,seed=seed)
    path = WORK/f"net_{fold}_{method}_{seed}"
    if path.with_suffix(".json").exists():
        old = read(path.with_suffix(".json"))
        assert old["version"]==version and sha(path.with_suffix(".pt"))==old["weights"]
        assert sha(path.with_suffix(".npz"))==old["prediction"]
        return
    train,test = block(fold,"train"),block(fold,"validation",False)
    mu,sd = train["x"].mean((0,1)),train["x"].std((0,1)).clip(1.e-4)
    gpu = lambda x:t.as_tensor(x,dtype=t.float32,device="cuda")
    x,P,y = gpu((train["x"]-mu)/sd),gpu(train["P"]),gpu(train["y"])
    target = y@gpu(train["J"])
    weight = gpu(np.where(train["ref"],.35,1.))
    net = CausalReadout(method).cuda()
    opt = t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002,fused=True)
    losses = []
    for epoch in range(EPOCHS):
        total = []
        opt.param_groups[0]["lr"] = .002*(.1+.9*np.cos(epoch*np.pi/(2*EPOCHS))**2)
        order = np.random.default_rng([38076,seed,epoch]).permutation(len(x))
        for ids in t.from_numpy(order).cuda().split(BATCH):
            pred,tau = net(x[ids],P[ids])
            cost = (pred-y[ids]).square().mean((1,2))
            if tau is not None:
                cost = cost+.5*((tau-target[ids])/.25).square().mean((1,2))
            loss = (cost*weight[ids]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total.append(loss.detach())
        losses.append(float(t.stack(total).mean()))
        assert np.isfinite(losses[-1])
    net.eval()
    pred = {}
    with t.inference_mode():
        for key,lag in [("live",0),("minus2",2)]:
            a = test["x"].copy()
            if lag:
                # Use the genuinely earlier pose and inputs. No later kinematics in the readout.
                a = a[:,:-lag]
            p = inverse(a[:,-1,8:12])
            result = net(gpu((a-mu)/sd),gpu(p))[0].cpu().numpy()
            assert np.isfinite(result).all()
            pred[key] = result
    t.save(dict(weights=net.state_dict(),mean=t.tensor(mu),sd=t.tensor(sd)),path.with_suffix(".pt"))
    save(path.with_suffix(".npz"),**pred)
    write(path.with_suffix(".json"),dict(version=version,weights=sha(path.with_suffix(".pt")),
          prediction=sha(path.with_suffix(".npz")),training=losses,
          params=sum(z.numel()for z in net.parameters()),peak_mib=t.cuda.max_memory_allocated()/2**20))
    print("trained",fold,method,seed,round(losses[-1],5),flush=True)


def report():
    rows = []
    for fold in FOLDS:
        scores = block(fold,"validation")
        desc = read(WORK/"data.json")["files"][fold+"_validation.npz"]["directions"]
        pre = [(k,"live",0,v)for k,v in load(WORK/f"base_{fold}.npz").items()]
        for method in MODES:
            for seed in SEEDS:
                p = WORK/f"net_{fold}_{method}_{seed}.npz"
                assert sha(p)==read(p.with_suffix(".json"))["prediction"]
                pre.extend([(method,k,seed,v)for k,v in load(p).items()])
        for method,timing,seed,arr in pre:
            for i,direction in enumerate(desc):
                select = scores["rec"]==i
                isref = bool(scores["ref"][select][0])
                assert (scores["ref"][select]==isref).all()
                for j,h in enumerate(STEPS):
                    ref = scores["y"][select,j]
                    pred = arr[select,j]
                    norm = np.linalg.norm(pred,axis=1)
                    active = np.linalg.norm(ref,axis=1)>1.
                    err = np.linalg.norm(ref-pred,axis=1)
                    rows.append(dict(fold=fold,method=method,timing=timing,seed=seed,direction=direction,
                        reference=int(isref),step=h,n=len(err),above_1N=int(active.sum()),
                        rmse_vector_N="" if isref else float(np.sqrt(np.mean(err**2))),
                        mae_axis_N="" if isref else float(np.mean(abs(ref-pred))),
                        active_rmse_N=float(np.sqrt(np.mean(err[active]**2))) if active.any() else "",
                        magnitude_N=float(norm.mean()),rate_1N=float((norm>1.).mean())))
    export_csv("omx.csv",rows)
    print("rows",len(rows))


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
        for f in FOLDS:
            baseline(f)
    elif sys.argv[1]=="train":
        for j in FOLDS:
            for method in MODES:
                for seed in SEEDS:
                    fit(j,method,seed)
    elif sys.argv[1]=="report":
        report()
