"""Matched Transformer updates with six physical derivatives and a discrete lag mixture."""
import argparse,hashlib,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from p19_bench import digest,store_json
import p26_core as drive
import p29_path as mech
import p29_fit as prior
from p26_model import slice_data,SEEDS,tensor,altered,loss,AXES
from p26_train import configure
from p26_paired import grouping
from p27_model import history,clipped
from p26_score import RES

STEPS=512
MODES=("weight","joint")
SRC=Path(__file__)
CODE={**prior.CODE,**drive.CODE,**{k:digest(SRC.with_name(k)) for k in
       ("p26_model.py","p26_paired.py","p27_model.py","p29_fit.py","p32_fit.py")}}
TASKS=[(mode,s) for s in SEEDS for mode in MODES]


def make(c,seed):
    model,receipt=prior.load(c,"vote_value",seed)
    assert receipt in json.loads((RES/"p29_joint.json").read_text())["models"]
    assert model.output[-1].weight[1:].abs().max()==0 and model.output[-1].bias[1:].abs().max()==0
    model.variant="joint"
    model.mechanical=nn.Linear(48,3)
    nn.init.zeros_(model.mechanical.weight);nn.init.zeros_(model.mechanical.bias)
    return model,receipt["sha"]


def infer(model,a,kind):
    h=history(a)
    saved=[]
    hook=model.output[-1].register_forward_pre_hook(lambda layer,args:saved.append(args[0]))
    try:w,dr,_,_=model.infer_history(h)
    finally:hook.remove()
    base=h["p"][:,:,10:13]
    orig=torch.cat([base[:,:,:1],base[:,:,1:].log()],2)
    mechanical=model.mechanical(saved[0][:,4:]).tanh().double()
    z=torch.cat([.35*(dr-orig),mechanical*mechanical.new_tensor([.055,.10,.10])],2)
    if kind=="weight":z=z*0.
    return w,z


def params(a,z):
    p=a["extra"]
    d=np.concatenate([p[:,:,10:11],np.log(p[:,:,11:13])],2)
    return mech.update(dict(extra=altered(p,d+z[:,:,:3])),z[:,:,3:])


class Six(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,x,c,a):
        zz=z.detach().numpy();p=params(a,zz)
        y,d,_,_=drive.branch(x,a["rx"][:,:,0],p,a["plan"],a["gain"],step=5)
        # Take mechanical tangents at exactly the same corrected physical point.
        q,g=mech.branch(c,dict(a,extra=p),np.zeros_like(zz[:,:,3:]))
        np.testing.assert_allclose(q,y,atol=1.e-8,rtol=1.e-7)
        high=[]
        for grad in (d,g):
            blocked=np.abs(grad).max((2,3,4,5))>1.e3
            grad[blocked]=0.
            high.append(float(blocked.mean()))
        a["blocked"]=high
        ctx.save_for_backward(tensor(np.concatenate([d,g],-1)))
        return tensor(y)

    @staticmethod
    def backward(ctx,grad):
        d,=ctx.saved_tensors
        return (grad[...,None]*d).sum((2,3,4)).double(),None,None,None


def metrics(net,x,c,a,mode):
    w,z=infer(net,a,mode)
    pilot=tensor(a["pilot"])
    if mode=="joint":
        z.register_hook(clipped)
        y1=Six.apply(z,x,c,a)
        paths=torch.cat([pilot[:,:4],y1],1)
    else:paths=pilot
    y=(paths*w[:,:,None,None,None]).sum(1)
    p=tensor(np.concatenate([a["p"],a["extra"]],1)[:,:,AXES])
    h=p[:,4:,1:].clone()
    p[:,4:,1:]=torch.cat([h[:,:,:1]+z[:,:,:1].float(),h[:,:,1:]*z[:,:,1:3].float().exp()],2)
    base=loss(a,(y,w,p,z),"guided")
    ref=tensor(a["ref"][:,::5])[:,None,None]
    def price(path):
        rms=((path[...,0]-ref).square().mean(-1)+1e-12).sqrt()
        return 1000*rms+2*path[...,1].abs().amax(-1)+2*path[...,2].abs().amax(-1)
    pred=(w[:,:,None]*price(paths)).sum(1)
    target=price(tensor(a["y"])[:,None])[:,0]
    i,j=torch.triu_indices(7,7,1)
    pair=F.smooth_l1_loss(torch.asinh((pred[:,i]-pred[:,j])/3),torch.asinh((target[:,i]-target[:,j])/3),beta=.5)
    delta=target-target.amin(1,keepdim=True)
    risk=((-pred/1.5).softmax(1)*(torch.log1p(delta/2.)+F.relu(delta-5.).clamp(max=40.)/10.)).sum(1).mean()
    dq=(y[...,0]-tensor(a["y"])[...,0])/.02
    v=(dq[:,1:]-dq[:,:1]).reshape(-1,4,6,40)
    inter=((v[:,1:]-v[:,:1]).square().mean(-1)+1.e-8).sqrt().mean()
    return base+.24*pair+.24*risk+.28*inter+.05*z.float().square().mean(),z


def fit(task):
    x,c,v,mode,s,smoke=task
    configure(s)
    net,init=make(c,s);net.train()
    arr=prior.arrays(x,c,"impact",smoke)
    order=grouping(s)[:STEPS]
    opt=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.01)
    dest=v/"private"/f"world_{mode}_{s}.pt"
    assert smoke or not dest.exists()
    tr=[];chunk=[];started=time.monotonic()
    for i,ids in enumerate(order[:3] if smoke else order,1):
        a=slice_data(arr,np.arange(16) if smoke else ids)
        opt.zero_grad(set_to_none=True)
        obj,z=metrics(net,x,c,a,mode)
        obj.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(obj)
        if i==1:
            assert net.output[-1].weight.grad[0].norm()>0
            if mode=="joint":
                assert net.output[-1].weight.grad[1:].norm()>0 and net.mechanical.weight.grad.norm()>0
                assert net.serial.linear1.weight.grad.norm()>0
            assert z.abs().max()<1.e-6
        opt.step()
        chunk.append([obj.item(),norm.item(),*a.get("blocked",[0.,0.]),*z.detach().abs().mean((0,1)).tolist()])
        if not i%64:
            tr.append([i,*np.mean(chunk,0).tolist()]);chunk=[]
            print(mode,s,i,round(tr[-1][1],6),round(time.monotonic()-started,1),flush=True)
    if smoke:
        print("PASS smoke",mode,s,chunk[-1],flush=True);return
    elapsed=time.monotonic()-started
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=STEPS),dest)
    record=dict(mode=mode,seed=s,initial=init,sha=digest(dest),code=CODE,curve=tr,seconds=elapsed,
                source=prior.tag(c,"vote_value",s)["inputs"],train=19122001,steps=STEPS,
                order=hashlib.sha256(order.tobytes()).hexdigest())
    store_json(dest.with_suffix(".json"),record)
    return record


def load(c,v,mode,s):
    f=v/"private"/f"world_{mode}_{s}.pt"
    r=json.loads(f.with_suffix(".json").read_text())
    assert r["code"]==CODE and r["sha"]==digest(f) and r["mode"]==mode and r["seed"]==s
    net,initial=make(c,s)
    assert r["initial"]==initial and r["steps"]==STEPS
    ck=torch.load(f,map_location="cpu",weights_only=True)
    assert ck["step"]==STEPS and all(int(o["step"])==STEPS for o in ck["opt"]["state"].values())
    net.load_state_dict(ck["net"])
    return net.eval()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","c","v"):p.add_argument(k,type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    jobs=[(a.x,a.c,a.v,mode,s,a.check) for mode,s in TASKS]
    if a.check:
        for task in jobs[:2]:fit(task)
    else:
        with ProcessPoolExecutor(6) as pool:records=list(pool.map(fit,jobs))
        store_json(a.v/"private/worlds.json",records)
        print("PASS six matched final checkpoints")
