"""Current external force magnitude from causal joint packets. Only the first date supplies labels."""
import sys
import subprocess
import time
import numpy as np
import torch as t
from torch import nn
from core38 import SEEDS,sha,signed,read,load,write,save
from closed38 import export
import contact_bag38 as bag
import contact_clock38 as clocks
from contact_bag38 import ROOT,MEMBERS

TRAIN=tuple(k for k in MEMBERS if k.startswith("03_"))
DEV=tuple(k for k in MEMBERS if k.startswith("04_"))
MODES=("fast","grid50")
CHANNELS=("position","effort","joint")
SIMPLE=("zero","shift","ridge")
METHODS=(*SIMPLE,*CHANNELS)
LAGS=(200,160,120,80,60,40,20,0)
SAMPLE=2000000
PERIOD=20000000
FLOOR=20.
C=ROOT/"fit"
P=ROOT/"pred"
for f in (C,P):
    f.mkdir(exist_ok=True)
SEAL=P/"locked.json"


def source():
    return {**bag.source(),**signed(__file__,clocks.__file__)}


def setup():
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)


def measured(k):
    f=bag.file(k)
    b=read(f.with_suffix(".json"))
    assert sha(f)==b["content"] and b["program"]==bag.source()
    return load(f,"joint_time","joint")


def grid(packet):
    t0,t1=packet["joint_time"][[0,-1]]
    return np.arange(t0+200000000,t1+1,SAMPLE,dtype=np.int64)


def asof(stamps,cut):
    idx=np.searchsorted(stamps,cut,side="right")-1
    use=idx>=0
    chosen=idx.clip(0)
    assert (stamps[chosen[use]]<=cut[use]).all()
    return chosen,use&((cut-stamps[chosen])<=40000000)


def features(x):
    assert x.shape[1:]==(8,6)
    rate=np.diff(x,axis=1)
    parts=x,rate,abs(rate),x-x[:,:3].mean(axis=1,keepdims=True)
    v=np.concatenate(parts,1).reshape(len(x),-1).astype("f")
    assert v.shape==(len(x),180)and np.isfinite(v).all()
    return v


def view(packet,mode):
    assert mode in MODES and set(packet)=={"joint","joint_time"}
    base=grid(packet)
    step=1 if mode=="fast"else 10
    at=base[::step]
    cut=at[:,None]-np.array(LAGS,dtype=np.int64)[None]*1000000
    idx,fresh=asof(packet["joint_time"],cut)
    if step==10:
        assert np.all((cut-packet["joint_time"][0])%PERIOD==0)
    memory=packet["joint"][idx]
    q=memory[:,:,:6]
    i=memory[:,:,12:]
    available=fresh.all(1)
    powered=(i!=0).any(2).all(1)
    return dict(at=at,position=features(q),effort=features(i),angle_ok=available,
        joint_ok=powered&available,shift=np.linalg.norm(i[:,-1]-i[:,:3].mean(1),axis=1))


def external(key,times,topic="external"):
    assert key in TRAIN or SEAL.exists()
    assert topic in ("external","flange")
    a=load(bag.file(key),topic,topic+"_time")
    times0=a[topic+"_time"]
    f=a[topic][:,:3]
    first=times0<times0[0]+250000000
    idx,usable=asof(times0,times)
    usable&=times>=times0[0]+250000000
    center=np.median(f[first],axis=0)
    v=np.linalg.norm(f[idx]-center,axis=1)
    return v,usable,idx


def check_view():
    packet=measured("03_02")
    results=[]
    for mode in MODES:
        full=view(packet,mode)
        pivot=len(full["at"])//2
        cutoff=full["at"][pivot]
        late=packet["joint_time"]>cutoff
        alt=packet["joint"].copy()
        alt[late]=.5-alt[late]
        second=view(dict(packet,joint=alt),mode)
        for name in full:
            np.testing.assert_array_equal(second[name][:pivot+1],full[name][:pivot+1])
        if mode=="grid50":
            # A 50 Hz invocation cannot see other arrivals even if they are in the bag.
            q=np.arange(packet["joint_time"][0],packet["joint_time"][-1]+1,PERIOD)
            x,_=asof(packet["joint_time"],q)
            revised=packet["joint"].copy()
            keep=np.zeros(len(revised),bool)
            keep[x]=True
            revised[~keep]+=17.
            result=view(dict(packet,joint=revised),mode)
            for name in full:
                np.testing.assert_array_equal(result[name],full[name])
        results.append(dict(mode=mode,cut=pivot+1,total=len(full["at"])))
    print("prefix",results,flush=True)
    return results


def organize(mode):
    info=[]
    parts=[]
    for key in TRAIN:
        a=view(measured(key),mode)
        y,valid,_=external(key,a["at"])
        use=valid&a["joint_ok"]
        positive=use&(y>=FLOOR)
        free=use&(y<FLOOR)
        w=np.zeros(len(y))
        for mark in (positive,free):
            if mark.any():
                w[mark]=1./mark.sum()
        if use.any():
            w/=w.sum()
            parts.append((a["position"][use],a["effort"][use],a["shift"][use],y[use],w[use]))
        info.append(dict(record=key,mode=mode,queries=len(y),valid=int(valid.sum()),used=int(use.sum()),
                         high=int(positive.sum()),low=int(free.sum())))
    q,i,d,y,w=[np.concatenate(a)for a in zip(*parts,strict=True)]
    w/=w.sum()
    assert len(parts)>=1 and np.isfinite(w).all()and w.min()>0
    x=np.column_stack([q,i])
    mu=w@x
    sig=np.sqrt(np.maximum(0.,w@(x.astype("d")**2)-mu**2)).clip(1.e-7)
    h=np.maximum(-8.,np.minimum(8.,(x-mu)/sig)).astype("f")
    amp=np.sum(w*y*d)/(np.sum(w*d*d)+1.e-10)
    assert amp>=0.
    a=np.column_stack([np.ones(len(h)),h])
    A=a.T@(a*w[:,None])
    penalty=np.eye(A.shape[0])*.02
    penalty[0,0]=0.
    coeff=np.linalg.solve(A+penalty,a.T@(y*w))
    return h,y,w,dict(mu=mu,sigma=sig,scale=amp,coef=coeff),info


class Readout(nn.Module):
    def __init__(self,channel):
        super().__init__()
        self.name=channel
        self.map=nn.Sequential(nn.Linear(360 if channel=="joint"else 180,64),nn.SiLU(),
                              nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1),nn.Softplus())

    def forward(self,x):
        if self.name=="position":
            x=x[:,:180]
        if self.name=="effort":
            x=x[:,180:]
        return self.map(x)[:,0]


def spec(mode):
    return dict(source=source(),train=sha(ROOT/"contact_fit_clock.json"),mode=mode,
         input={k:sha(bag.file(k))for k in TRAIN},updates=1200,batch=512,scale_N=100.,seed=list(SEEDS))


def label(mode,m,s):
    return C/f"{mode}_{m}_{s}.pt"


def fit(mode):
    setup()
    assert read(ROOT/"contact_fit_clock.json")["files"]==17
    design=spec(mode)
    x,y,w,base,details=organize(mode)
    p=C/(mode+"_scale.npz")
    save(p,**base)
    export(C/(mode+"_rows.csv"),details)
    rows=[]
    trace=[]
    z=t.from_numpy(x)
    target=t.from_numpy(y.astype("f"))/100.
    probs=t.from_numpy(w)
    for channel in CHANNELS:
        for seed in SEEDS:
            path=label(mode,channel,seed)
            info=path.with_suffix(".json")
            if not info.exists():
                t.manual_seed(seed)
                net=Readout(channel)
                opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
                sampler=t.Generator().manual_seed(81000+seed)
                losses=[]
                for it in range(1200):
                    u=t.multinomial(probs,512,replacement=True,generator=sampler)
                    opt.param_groups[0]["lr"]=.002*(.5+.5*np.cos(np.pi*it/1200))
                    pred=net(z.index_select(0,u))
                    loss=(pred-target.index_select(0,u)).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    size=t.nn.utils.clip_grad_norm_(net.parameters(),3.)
                    assert t.isfinite(loss)and t.isfinite(size)
                    opt.step()
                    losses.append(float(loss.detach()))
                temp=path.with_suffix(".tmp")
                t.save(net.state_dict(),temp)
                temp.replace(path)
                progress=[float(np.mean(losses[j:j+100]))for j in range(0,1200,100)]
                write(info,dict(recipe=design,sha=sha(path),model=channel,seed=seed,loss=progress))
            r=read(info)
            assert r["recipe"]==design and sha(path)==r["sha"] and r["model"]==channel and r["seed"]==seed
            rows.append(dict(mode=mode,method=channel,seed=seed,rows=len(y),sha=sha(path),steps=1200,
                             init100=r["loss"][0],last100=r["loss"][-1]))
            for j,val in enumerate(r["loss"],1):
                trace.append(dict(mode=mode,method=channel,seed=seed,end=100*j,scaled_mse=val))
            print(mode,channel,seed,len(y),flush=True)
    assert spec(mode)==design
    export(C/(mode+"_weights.csv"),rows)
    export(C/(mode+"_trace.csv"),trace)
    write(C/(mode+"_fit.json"),dict(recipe=design,weights=rows,normalizer=sha(p)))


def networks(mode):
    r=read(C/(mode+"_fit.json"))
    assert r["recipe"]==spec(mode)
    path=C/(mode+"_scale.npz")
    assert sha(path)==r["normalizer"]
    nets={}
    for item in r["weights"]:
        channel,s=item["method"],item["seed"]
        p=label(mode,channel,s)
        assert item["sha"]==sha(p)
        net=Readout(channel)
        net.load_state_dict(t.load(p,map_location="cpu",weights_only=True))
        nets[f"{channel}_{s}"]=net.eval()
    return load(path),nets


@t.inference_mode()
def infer(mode,models,obs):
    params,nets=models
    x=np.column_stack([obs["position"],obs["effort"]])
    h=np.clip((x-params["mu"])/params["sigma"],-8.,8.).astype("f")
    m=np.column_stack([np.ones(len(h)),h])
    estimates=dict(zero_0=np.zeros(len(h)),shift_0=params["scale"]*obs["shift"],
                   ridge_0=m@params["coef"])
    a=t.from_numpy(h)
    for key,net in nets.items():
        estimates[key]=np.concatenate([net(r).numpy()*100. for r in a.split(2048)])
    values={}
    for k,raw in estimates.items():
        ok=obs["angle_ok"]if k.startswith("position_") else obs["joint_ok"]
        values[k]=np.where(ok,np.maximum(raw,0.),0.)
    return values


def predfile(key,mode):
    return P/f"{key}_{mode}.npz"


def lock():
    setup()
    rows={}
    assert read(ROOT/"contact_checked.json")["records"]==55
    fits={mode:sha(C/(mode+"_fit.json"))for mode in MODES}
    for mode in MODES:
        models=networks(mode)
        for key in DEV:
            packet=measured(key)
            v=view(packet,mode)
            x=infer(mode,models,v)
            f=predfile(key,mode)
            assert len(x)==12
            save(f,**x,valid=v["joint_ok"],motion=v["angle_ok"],at=v["at"])
            rows[f.name]=sha(f)
        print("locked",mode,flush=True)
    assert len(rows)==76
    write(SEAL,dict(weights=fits,input=sha(ROOT/"contact_checked.json"),predictions=rows,source=source()))


def wait_train(stage):
    required=[bag.filename(k).with_suffix(".checked.json")for k in (*TRAIN,*bag.NOTES)]
    code=ROOT.parent.parent/"state"/(stage+".rc")
    assert stage.replace("_","").isalnum()
    while not all(f.is_file()for f in required):
        if code.exists():
            raise RuntimeError("Missing verified first-date archive members")
        if subprocess.run(["tmux","has-session","-t","=as-r38-"+stage],capture_output=True).returncode:
            if all(f.is_file()for f in required):
                break
            raise RuntimeError("Input session no longer active")
        time.sleep(25)


def train_ready():
    bag.collect(TRAIN,"contact_fit")
    clocks.check("contact_fit")
    write(C/"prefix.json",dict(inputs=check_view(),source=source()))
    for mode in MODES:
        fit(mode)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="pilot":
        setup()
        write(C/"prefix.json",dict(inputs=check_view(),source=source()))
    elif arg=="train":
        if len(sys.argv)==3:
            wait_train(sys.argv[2])
        train_ready()
    elif arg=="lock":
        lock()
    else:
        raise ValueError(arg)
