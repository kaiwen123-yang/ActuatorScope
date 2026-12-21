"""Bound tangents locally and compare permissions to move drive / mechanical coordinates."""
import argparse,json,time,hashlib
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import p32_fit as old
from p32_fit import configure,SEEDS,STEPS,drive,mech,tensor,digest,store_json,params,grouping,slice_data
from p26_score import RES

MODES=["drive","mech","both"]
MASKS={"drive":[1,1,1,0,0,0],"mech":[0,0,0,1,1,1],"both":[1]*6}
CODE={**old.CODE,Path(__file__).name:digest(Path(__file__))}
ORIGINAL=old.infer
LIMIT=1000.


def infer(net,a,mode):
    w,z=ORIGINAL(net,a,"joint")
    return w,z*z.new_tensor(MASKS[mode])


def tangent(x,c,a,z):
    p=params(a,z)
    y,d,_,activation=drive.branch(x,a["rx"][:,:,0],p,a["plan"],a["gain"],step=5)
    q,g=mech.branch(c,dict(a,extra=p),np.zeros_like(z[:,:,3:]))
    np.testing.assert_allclose(q,y,atol=1e-8,rtol=1e-7)
    assert np.isfinite(d).all() and np.isfinite(g).all()
    return y,d,g,activation


def tame(g):
    # Preserve the direction of the three-dimensional derivative for this scalar output.
    scale=np.maximum(1.,np.max(np.abs(g),axis=-1)/LIMIT)
    return g/scale[...,None],scale


class Local(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,x,c,a):
        y,d,g,_=tangent(x,c,a,z.detach().numpy())
        arrays=[];stats=[]
        for group in (d,g):
            bounded,scale=tame(group)
            high=scale>1.
            stats.extend([high.any((2,3,4)).mean(),high.mean(),(scale-1).max()])
            arrays.append(bounded)
        a["counts"]=stats
        ctx.save_for_backward(tensor(np.concatenate(arrays,-1)))
        return tensor(y)

    @staticmethod
    def backward(ctx,out):
        d,=ctx.saved_tensors
        return (out[...,None]*d).sum((2,3,4)).double(),None,None,None


def train(job):
    x,c,z,mode,s,smoke=job
    configure(s)
    net,init=old.make(c,s);net.train()
    data=old.prior.arrays(x,c,"impact",smoke)
    dest=z/"private"/f"world_{mode}_{s}.pt"
    order=grouping(s)[:STEPS]
    sig=dict(code=CODE,mode=mode,seed=s,initial=init,steps=STEPS,train=19122001,
             source=old.prior.tag(c,"vote_value",s)["inputs"],order=hashlib.sha256(order.tobytes()).hexdigest())
    ref=next(r for r in json.loads((RES/"p32_world.json").read_text())["models"] if r["seed"]==s and r["mode"]=="weight")
    assert all(sig[k]==ref[k] for k in ("initial","order","steps","source","train"))
    if not smoke and dest.with_suffix(".json").exists():
        load(c,z,mode,s)
        return json.loads(dest.with_suffix(".json").read_text())
    opt=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.01)
    curve=[];bucket=[];start=time.monotonic()
    # Keep the original loss and the per-sample VJP bound identical to P32.
    with patch.object(old,"Six",Local),patch.object(old,"infer",lambda n,a,_:infer(n,a,mode)):
        for i,idx in enumerate(order[:3] if smoke else order,1):
            a=slice_data(data,np.arange(16) if smoke else idx)
            opt.zero_grad(set_to_none=True)
            loss,delta=old.metrics(net,x,c,a,"joint")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if i==1:
                assert net.output[-1].weight.grad[0].norm()>0 and net.serial.linear1.weight.grad.norm()>0
                assert (net.output[-1].weight.grad[1:].norm().item()>0)==(mode!="mech")
                assert (net.mechanical.weight.grad.norm().item()>0)==(mode!="drive")
                assert delta.abs().max()<1e-6
            assert torch.isfinite(loss)
            opt.step()
            bucket.append([loss.item(),norm.item(),*a["counts"],*delta.detach().abs().mean((0,1)).tolist()])
            if i%64==0:
                curve.append([i,*np.mean(bucket,0).tolist()]);bucket=[]
                print(mode,s,i,round(curve[-1][1],6),round(time.monotonic()-start,1),flush=True)
    if smoke:
        print("PASS",mode,"matched forward, masked gradients",bucket[-1][:8],flush=True);return
    sec=time.monotonic()-start
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=STEPS),dest)
    rec=dict(**sig,sha=digest(dest),curve=curve,seconds=sec)
    store_json(dest.with_suffix(".json"),rec)
    return rec


def load(c,z,mode,s):
    f=z/"private"/f"world_{mode}_{s}.pt"
    r=json.loads(f.with_suffix(".json").read_text())
    assert r["code"]==CODE and digest(f)==r["sha"] and (r["mode"],r["seed"])==(mode,s)
    net,init=old.make(c,s);assert r["initial"]==init
    ck=torch.load(f,weights_only=True,map_location="cpu")
    assert ck["step"]==STEPS and all(int(w["step"])==STEPS for w in ck["opt"]["state"].values())
    net.load_state_dict(ck["net"])
    assert (net.mechanical.weight.norm().item()>0)==(mode!="drive")
    assert (net.output[-1].weight[1:].norm().item()>0)==(mode!="mech")
    return net.eval()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","c","z"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=9);p.add_argument("--check",action="store_true")
    a=p.parse_args()
    tasks=[(a.x,a.c,a.z,mode,s,a.check) for s in SEEDS for mode in MODES]
    if a.check:
        for task in tasks[:3]:train(task)
    else:
        with ProcessPoolExecutor(a.jobs) as pool:r=list(pool.map(train,tasks))
        store_json(a.z/"private/worlds.json",r)
        print("PASS nine final world models")
