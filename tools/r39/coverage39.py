"""Causal 50 Hz innovations and missing-evidence conventions on locked development days."""
from base39 import *
import torch as t
from torch import nn
import contact_fit38 as data
import contact_score38 as prior
import contact39 as first
from latent_train38 import save_torch
from jobs39 import job,run

ROOT=OUT/"coverage"
ROOT.mkdir(exist_ok=True)
SIGNALS=("angle","effort","combined")
WEIGHT=("uniform","balanced")
FITS=[(q,r,s)for q in SIGNALS for r in WEIGHT for s in SEEDS]
N=1200


def design(x):
    # Same eight historical reads, ending at query time. No clock or absolute pose features.
    v=x[:,:48].astype("d").reshape(-1,8,6)
    center=v[:,:3].mean(1)
    recent=v[:,3:]-center[:,None]
    step=np.diff(v,axis=1)
    acceleration=np.diff(step,axis=1)
    joined=np.concatenate([recent,step,acceleration],1)
    z=np.stack([np.linalg.norm(joined,axis=2),abs(joined).max(2),abs(joined).mean(2)],2)
    last=np.stack([np.abs(recent[:,-1]),np.abs(step[:,-1]),np.abs(acceleration[:,-1])],1)
    return np.column_stack([z.reshape(len(x),-1),last.reshape(len(x),-1)])


def prepare():
    signs={}
    for part,keys in (("train",data.TRAIN),("check",data.DEV)):
        for k in keys:
            packet=data.measured(k)
            a=data.view(packet,"grid50")
            fields=dict(at=a["at"],ok=a["joint_ok"],angle=design(a["position"]),effort=design(a["effort"]))
            # Check both a suffix change and the complete removal of all between-query updates.
            cut=len(a["at"])//2
            tick=a["at"][cut]
            ids=np.searchsorted(packet["joint_time"],np.r_[packet["joint_time"][0]+np.arange(10)*data.PERIOD,a["at"]],side="right")-1
            unchanged=np.zeros(len(packet["joint"]),bool)
            unchanged[ids]=True
            b=packet["joint"].copy()
            b[(packet["joint_time"]>tick)|~unchanged]+=.51
            alt=data.view(dict(joint=b,joint_time=packet["joint_time"]),"grid50")
            for name in ("position","effort","joint_ok"):
                np.testing.assert_array_equal(a[name][:cut+1],alt[name][:cut+1])
            if part=="train":
                y,ok,_=data.external(k,fields["at"])
                fields.update(y=y,mask=ok)
            else:
                old=load(data.predfile(k,"grid50"))
                np.testing.assert_array_equal(old["valid"],fields["ok"])
                np.testing.assert_array_equal(old["at"],fields["at"])
            f=ROOT/(k+".npz")
            save(f,**fields)
            signs[k]=sha(f)
    write(ROOT/"data.json",dict(rows=signs,source=signed(__file__,data.__file__),
                 prior=sha(data.ROOT/"contact_result.json")))
    print(len(signs),flush=True)


def obs(k):
    p=ROOT/(k+".npz")
    assert read(ROOT/"data.json")["rows"][k]==sha(p)
    x=load(p)
    if k in data.DEV:
        assert set(x)=={"at","ok","angle","effort"}
    return x


def files(q,r,s):
    f=ROOT/f"{q}_{r}_{s}.npz"
    return [f,f.with_suffix(".pt"),f.with_suffix(".json")]


def feature(a,q):
    return np.column_stack([a["angle"],a["effort"]])if q=="combined"else a[q]


def fit(q,r,s):
    t.set_num_threads(1)
    t.manual_seed(s)
    t.use_deterministic_algorithms(True)
    rows=[]
    for k in data.TRAIN:
        a=obs(k)
        mask=a["ok"]&a["mask"]
        if not mask.any():
            continue
        y=a["y"][mask]
        weight=np.ones(len(y))
        if r=="balanced":
            for high in (y>=20.,y<20.):
                if high.any():
                    weight[high]=1./high.sum()
        rows.append((feature(a,q)[mask],y,weight/weight.sum()))
    x,y,w=[np.concatenate(b)for b in zip(*rows,strict=True)]
    w/=w.sum()
    sigma=np.sqrt(w@np.square(x)).clip(min=1.e-7)
    process=lambda a:t.as_tensor(np.arcsinh(a/sigma).clip(max=3.5),dtype=t.float32)
    X,Y=process(x),t.as_tensor(y/100.,dtype=t.float32)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),
                      nn.Linear(32,1),nn.Softplus())
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.0001)
    rng=np.random.default_rng(s+39125)
    sample=t.from_numpy(rng.choice(len(y),size=(N,512),p=w))
    for ix in sample:
        opt.zero_grad(set_to_none=True)
        out=net(X[ix]).ravel()
        loss=(out-Y[ix]).square().mean()
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        scheduler.step()
    net.eval()
    f,p,r0=files(q,r,s)
    save_torch(p,dict(model=net.state_dict(),scale=t.as_tensor(sigma)))
    with t.inference_mode():
        baseline=(net(X).ravel().numpy()*100.)[y<20.]
        threshold=max(20.,float(np.quantile(baseline,.999)))
        output={}
        for k in data.DEV:
            a=obs(k)
            v=net(process(feature(a,q))).ravel().numpy()*100.
            output[k]=np.where(a["ok"],v,0.)
    save(f,**output)
    write(r0,dict(sha=sha(f),weight=sha(p),threshold=threshold,train=len(y),method=q,balance=r,seed=s,
         steps=N,source=sha(__file__),inputs=sha(ROOT/"data.json"),params=sum(v.numel() for v in net.parameters())))
    print(q,r,s,len(y),threshold,flush=True)


def lock():
    report={}
    for case in FITS:
        x,w,m=files(*case)
        r=read(m)
        assert r["weight"]==sha(w)and r["sha"]==sha(x)and r["source"]==sha(__file__)
        report[x.stem]=sha(m)
    cells=[[],[]]
    for k in data.TRAIN:
        a=obs(k)
        for j,valid in enumerate((~a["ok"],a["ok"])):
            mask=a["mask"]&valid
            if mask.any():
                cells[j].append(a["y"][mask].mean())
    write(ROOT/"frozen.json",dict(results=report,priors=[float(np.mean(x))for x in cells],
             counts=[len(x)for x in cells],source=sha(__file__)))
    print("locked",len(report),flush=True)


def graph():
    yield job("read",["coverage39.py","prepare"],[ROOT/(k+".npz")for k in (*data.TRAIN,*data.DEV)]+[ROOT/"data.json"],
              sources=[Path(data.__file__),SRC/"contact39.py"])
    keys=[]
    for q,r,s in FITS:
        key=f"{q}_{r}_{s}"
        keys.append(key)
        yield job(key,["coverage39.py",q,r,s],files(q,r,s),deps=["read"])
    yield job("seal",["coverage39.py","lock"],[ROOT/"frozen.json"],deps=keys)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="queue":
        run("coverage",graph(),dict(cpu=5,gpu=1),check="--check"in sys.argv)
    elif mode=="prepare":
        prepare()
    elif mode=="lock":
        lock()
    else:
        fit(mode,sys.argv[2],int(sys.argv[3]))
