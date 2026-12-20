"""Matched posterior fits on natural P19 histories. No designed packet IDs are available."""
from pathlib import Path
import argparse,json,itertools
import numpy as np
import torch
import torch.nn.functional as F
from p27_order_fit import Recognizer,templates,packets,rec,STEPS
from p26_model import batch
from p19_bench import digest,store_json
import p26_core as core

MODES=("plain","responses","events")
TASKS=[(k,s) for k in MODES for s in rec.SEEDS]
CODE={k:digest(Path(__file__).with_name(k)) for k in
        ("p27_natural.py","p27_order_fit.py","p27_recognize.py","p26_id_fit.py")}


def bank(u):
    d,f,v,a=np.array(list(itertools.product(*rec.LEVELS))).T
    d=d.astype(int)
    x=np.zeros((len(u),108))
    r=x.copy();speed=x.copy()
    oldv=olda=np.zeros(x.shape,dtype=bool)
    out=np.zeros((len(u),30,108,9))
    for t in range(240):
        r+=f*(u[:,np.maximum(0,t-d)]-r)
        request=(r-x)*1000.
        dv=np.clip(request,-v,v)-speed
        fv=np.abs(request)>v
        fa=np.abs(dv)>.001*a
        speed+=np.clip(dv,-.001*a,.001*a)
        x+=.001*speed
        out[:,t//8]+=np.stack([(r-u[:,t,None])/.02,(x-u[:,t,None])/.03,speed/10.,np.abs(speed)/10.,
                            fv,fa,fv&fa,oldv&~fv,olda&~fa],-1)
        oldv,olda=fv,fa
    out/=8.
    return torch.from_numpy((out-out.mean(2,keepdims=True)).astype("f"))


def histories(rx):
    u=rx[:,:,0]
    valid=rx[:,:,4]==0.
    n=len(u)
    assert np.isfinite(u).all()
    j=np.maximum.accumulate(np.where(valid,np.arange(1,241),0),axis=1)
    first=np.column_stack([u[:,0],np.zeros(n)])
    source=np.concatenate([first[:,None],rx[:,:,[1,5]]],axis=1)
    q,i=source[np.arange(n)[:,None],j].transpose(2,0,1)
    def diff(a):return np.diff(a,axis=1,prepend=a[:,:1])
    sign=np.where((u[np.arange(n),np.abs(u-u[:,:1]).argmax(1)]-u[:,0])<0,-1.,1.)
    y=(u-u[:,:1])*sign[:,None]
    z=np.stack([y/.3,(u-q)*sign[:,None]/.1,diff(y)/.01,diff(q)*sign[:,None]/.003,
                i*sign[:,None]/4.,diff(i)*sign[:,None]/.3,valid,np.zeros_like(y)],1)
    assert np.isfinite(z).all()
    return torch.from_numpy(z.clip(-12,12).astype("f")),y


def classes(theta):
    a=rec.key(theta)
    return (a[...,0]*3+a[...,1])*9+a[...,2]*3+a[...,3]


def signature(root):
    return [digest(root/"train"/f"batch_{j:04d}.json") for j in range(0,1024,32)]


def prepare(root,d):
    torch.testing.assert_close(bank(np.stack(packets())),templates(),atol=1.e-6,rtol=1.e-6)
    data=[];labels=[];tpl=[]
    for j in range(0,1024,32):
        a=batch(root,"train",j)
        x,u=histories(a["rx"])
        alt=a["rx"].copy()
        alt[:,:,1:3][alt[:,:,4]!=0.]=np.nan
        alt[:,:,5][alt[:,:,4]!=0.]=np.nan
        xx,uu=histories(alt)
        torch.testing.assert_close(x,xx,atol=0.,rtol=0.)
        np.testing.assert_array_equal(uu,u)
        np.testing.assert_array_equal(u,np.repeat(u[::4],4,0))
        data.append(x);tpl.append(bank(u[::4]))
        labels.append(classes(torch.from_numpy(core.labels(root,"train",j)["theta"][:,2:])))
    f=d/"private"/"natural"
    f.mkdir(exist_ok=False)
    torch.save((torch.cat(data),torch.cat(tpl),torch.cat(labels)),f/"train.pt")
    store_json(f/"inputs.json",dict(source=signature(root),code=CODE,sha=digest(f/"train.pt")))
    print("PASS packet agreement and invalid-slot checks on 8192 histories")


def fit(root,d,worker):
    mode,seed=TASKS[worker]
    rec.configure(seed)
    folder=d/"private"/"natural"
    meta=json.loads((folder/"inputs.json").read_text())
    assert meta==dict(source=signature(root),code=CODE,sha=digest(folder/"train.pt"))
    path=folder/f"{mode}_{seed}.pt"
    assert not path.exists()
    x,tpl,y=torch.load(folder/"train.pt",weights_only=True,map_location="cpu",mmap=True)
    net=Recognizer(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    gen=torch.Generator().manual_seed(7100+seed)
    trace=[]
    for step in range(STEPS):
        ix=torch.randint(len(x),(64,),generator=gen)
        post=net(x[ix],tpl[ix//4])
        loss=F.nll_loss(post.flatten(1),y[ix])
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        if (step+1)%128==0:
            trace.append([step+1,loss.item()])
            print(mode,seed,trace[-1],flush=True)
    torch.save(net.state_dict(),path)
    store_json(path.with_suffix(".json"),dict(mode=mode,seed=seed,trace=trace,
                  inputs=digest(folder/"inputs.json"),sha=digest(path),code=CODE))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path)
    p.add_argument("--worker",type=int,choices=range(9))
    a=p.parse_args()
    rec.configure(5101)
    if a.worker is None:prepare(a.x,a.d)
    else:fit(a.x,a.d,a.worker)
