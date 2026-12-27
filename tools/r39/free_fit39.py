"""Fit currents from non-contact records only. Six CPU workers may run independently."""
from base39 import *
import time
import torch as t
from torch import nn
import free_data39 as data
from free_data39 import ROOT,META,NETS,LINEAR,AXES,INNER,paths
from latent_train38 import save_torch

STEPS=1024
BATCH=128
SHAPE=dict(motion50=(50,8),error12=(12,12),error50=(50,12),residual50=(50,8),past50=(50,16))
LOCK=ROOT/"currents.json"


def source():
    return {**data.source(),**signed(__file__,SRC/"../r38/latent_train38.py")}


def fixed():
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)


class Readout(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.track=nn.LSTM(k,128,num_layers=2,batch_first=True,dropout=.1)
        self.head=nn.Sequential(nn.Linear(128,256),nn.SiLU(),nn.Linear(256,4))

    def forward(self,x):
        _,(h,_)=self.track(x)
        return self.head(h[-1])


def tensors(d,fit,m):
    length,columns=SHAPE[m]
    x=d["inputs"][:,:columns]
    w=data.weights(d,fit)
    center=w@x[fit]
    unit=np.sqrt(w@np.square(x[fit]-center)).clip(1.e-6)
    baseline=data.baseline(d,fit,"physics"if m=="residual50"else "mean")
    residual=d["current"][fit]-baseline[fit]
    typical=np.sqrt(w@(residual**2).mean(1)).clip(min=1.e-6)
    convert=lambda a:t.from_numpy(np.ascontiguousarray(a,dtype="f"))
    return convert((x-center)/unit),convert(residual/typical),baseline,typical,center,unit


def batches(d,fit,s,a,fold):
    seed=[391001,ord(a),fold,s]
    p=data.weights(d,fit)
    return np.random.default_rng(seed).choice(len(fit),size=(STEPS,BATCH),p=p)


def inputs(x,index,m):
    window=SHAPE[m][0]
    return x[t.from_numpy(index[:,None]+np.arange(1-window,1))]


def state(a,m,s,fold):
    return dict(axis=a,method=m,seed=s,fold=fold,steps=STEPS,batch=BATCH,
        sources=source(),input=sha(META),threads=1)


def neural(d,fit,ix,a,m,s,fold,path,until):
    assert m in NETS and s in SEEDS and 0<until<=STEPS
    t.manual_seed(s)
    x,y,free,scale,center,unit=tensors(d,fit,m)
    sh=SHAPE[m]
    model=Readout(sh[1])
    opt=t.optim.AdamW(model.parameters(),lr=.001,weight_decay=1.e-6)
    recipe=state(a,m,s,fold)
    sample=batches(d,fit,s,a,fold)
    start=0
    loss_log=[]
    if path.is_file():
        ck=t.load(path,map_location="cpu",weights_only=True)
        assert ck["recipe"]==recipe
        start=ck["step"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        t.set_rng_state(ck["rng"])
        loss_log=ck["curve"]
        assert start<=until and len(loss_log)==start
    model.train()
    tic=time.monotonic()
    for step in range(start,until):
        use=sample[step]
        opt.zero_grad(set_to_none=True)
        z=model(inputs(x,fit[use],m))
        loss=(z-y[use]).square().mean()
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        loss_log.append(float(loss.detach()))
        done=step+1
        if done%128==0 or done==until:
            save_torch(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=t.get_rng_state(),
                 curve=loss_log,step=done,recipe=recipe,center=t.tensor(center),unit=t.tensor(unit),
                 scale=float(scale)))
            print(a,m,s,fold,done,round(np.mean(loss_log[-128:]),6),round(time.monotonic()-tic,2),flush=True)
    model.eval()
    result=[]
    with t.inference_mode():
        for j in range(0,len(ix),256):
            k=ix[j:j+256]
            assert (d["uid"][k]==d["uid"][k+1-sh[0]]).all()
            result.append(free[k]+scale*model(inputs(x,k,m)).numpy().astype("d"))
    return np.vstack(result),dict(parameters=sum(a.numel()for a in model.parameters()),
              updates=until,start_loss=np.mean(loss_log[:128]),end_loss=np.mean(loss_log[-128:]),
              weight=sha(path),schedule=digest(sample))


def run(a,m,s,fold):
    fixed()
    d=data.get()
    fit,test=data.split(d,a,fold)
    f,r,*net=paths(a,m,s,fold)
    if m in LINEAR:
        assert not s and not net
        pred=data.baseline(d,fit,m)[test]
        meta=dict(parameters=0,updates=0,start_loss="",end_loss="",weight="",schedule="")
    else:
        pred,meta=neural(d,fit,test,a,m,s,fold,net[0],STEPS)
    assert pred.shape==(len(test),4) and np.isfinite(pred).all()
    save(f,rows=test,estimate=pred)
    write(r,dict(recipe=state(a,m,s,fold),output=sha(f),fit=digest(fit),query=digest(test),**meta))
    print(a,m,s,fold,len(test),flush=True)


def seal():
    fixed()
    d=data.get()
    signatures={}
    curves=[]
    queues={}
    for a,m,s in data.options():
        use=set()
        for fold in INNER:
            path,r,*net=paths(a,m,s,fold)
            v=read(r)
            assert v["output"]==sha(path) and v["recipe"]==state(a,m,s,fold)
            fit,test=data.split(d,a,fold)
            assert not use.intersection(test)
            use.update(test)
            assert v["fit"]==digest(fit)and v["query"]==digest(test)
            if m in NETS:
                assert v["weight"]==sha(net[0]) and v["updates"]==STEPS
                ck=t.load(net[0],map_location="cpu",weights_only=True)
                assert ck["recipe"]==v["recipe"]and len(ck["curve"])==ck["step"]==STEPS
                opt=ck["optimizer"]["state"]
                assert {int(y["step"])for y in opt.values()}=={STEPS}
                assert v["schedule"]==queues.setdefault((a,s,fold),v["schedule"])
                curves.append(dict(method=m,axis=a,seed=s,fold=fold,
                         **{k:v[k]for k in ("parameters","updates","start_loss","end_loss","weight","schedule")}))
            signatures[r.name]=sha(r)
    assert len(signatures)==270 and len(curves)==225
    export(ROOT/"report/free_models.csv",curves)
    write(LOCK,dict(subjects=signatures,steps=len(curves)*STEPS,models=len(curves),
                   signature=source(),summary=sha(ROOT/"report/free_models.csv")))
    print(len(signatures),len(curves)*STEPS,flush=True)


def pilot():
    fixed()
    d=data.get()
    fit,q=data.split(d,"x",0)
    q=q[::17]
    results=[]
    for m in NETS:
        base=ROOT/"pilot"/(m+"_a.pt")
        alt=ROOT/"pilot"/(m+"_b.pt")
        if base.exists()or alt.exists():
            raise FileExistsError("Keep the prior pilot and run in an empty pilot namespace")
        u,a=neural(d,fit,q,"x",m,6101,0,base,8)
        neural(d,fit,q,"x",m,6101,0,alt,3)
        w,b=neural(d,fit,q,"x",m,6101,0,alt,8)
        np.testing.assert_array_equal(u,w)
        c=t.load(base,map_location="cpu",weights_only=True)
        h=t.load(alt,map_location="cpu",weights_only=True)
        assert all(t.equal(x,h["model"][k])for k,x in c["model"].items())
        assert c["curve"]==h["curve"]
        results.append(dict(method=m,inputs=len(fit),queries=len(q),parameters=b["parameters"],
               steps=8,interrupted=3,max_error=float(abs(u-w).max())))
    write(ROOT/"report/free_pilot.json",dict(checks=results,inputs=sha(META),sources=source()))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="lock":
        seal()
    else:
        run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
