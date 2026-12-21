"""Value-aware joint system identification. Only the loss sees training labels, never the net."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import torch
import torch.nn.functional as F
from p19_bench import digest,store_json
from p26_train import configure
from p26_paired import grouping
from p26_model import tensor,slice_data,loss,plain_integrate,AXES,SEEDS
from p26_core import labels
from p27_model import ActionWorld,history,clipped
from p28_fit import SIG
from p29_bank import read,CODE as BANK
from p29_path import Roll,update,CODE as PATH

MODES=["control","vote_value","joint","raw_grad","no_risk","vote","fit_vote"]
PHYS={"joint","control","raw_grad","no_risk"}
TASKS=[(k,s) for k in MODES for s in SEEDS]
STEPS=1024
CODE={**SIG,**BANK,**PATH,Path(__file__).name:digest(Path(__file__))}
LIMIT=[.085,.16,.16]


def tag(c,k,s):
    return dict(mode=k,seed=s,code=CODE,train=19122001,steps=STEPS,
                order=hashlib.sha256(grouping(s).tobytes()).hexdigest(),
                inputs=hashlib.sha256("".join(digest(c/"cache"/f"train_{i:04d}.json")
                                      for i in range(0,1024,32)).encode()).hexdigest())


def arrays(x,c,key,pre=False):
    parts=[]
    for i in range(0,32 if pre else 1024,32):
        r,phase,a,cache=read(x,c,"train",i)
        lab=labels(r,phase,i)
        data={k:a[k] for k in ("rx","plan","ref","gain","p","w","info")}
        data.update({k:cache[key+"_"+k] for k in ("extra","errors","hist","action","pilot")})
        data.update(y=lab["y"],theta=lab["theta"])
        assert data["y"].shape==(256,7,40,3) and data["ref"].shape==(256,200)
        parts.append(data)
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def create():
    model=ActionWorld("vote")
    with torch.no_grad():
        model.output[-1].weight[1:]=0.;model.output[-1].bias[1:]=0.
    return model


def load(c,k,s):
    f=c/"private/models"/f"{k}_{s}.pt"
    receipt=json.loads(f.with_suffix(".json").read_text())
    assert receipt["cfg"]==tag(c,k,s) and receipt["sha"]==digest(f) and receipt["curve"][-1][0]==1024
    net=create()
    net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return net.eval(),receipt


def infer(net,h,actions):
    # Capture the unused three continuous logits of the P27 vote head. These
    # encode log Kp, load inertia and Coulomb scale instead of reference limits.
    saved=[]
    hook=net.output.register_forward_hook(lambda layer,args,output:saved.append(output))
    try:w,_,gate=net(h,actions)
    finally:hook.remove()
    z=saved[0][:,4:,1:].double().tanh()
    return w,z*z.new_tensor(LIMIT),gate


def project(w,g,prior,pilot,worlds):
    base=torch.einsum("bw,bwktc->bktc",prior,pilot)
    z=base[:,None]+g[:,None,:,:,None]*(worlds-base[:,None])
    return torch.einsum("bw,bwktc->bktc",w,z),z


def objective(c,a,net,k):
    h=history(a)
    w,z,g=infer(net,h,tensor(a["action"]))
    pilot=tensor(a["pilot"])
    if k in PHYS:
        if z.requires_grad:z.register_hook(clipped)
        actual=Roll.apply(z,c,a,k!="raw_grad")
        paths=torch.cat([pilot[:,:4],actual],1)
    else:paths=pilot
    y,projected=project(w,g,h["prior"],pilot,paths)
    pars=tensor(np.concatenate([a["p"],a["extra"]],1)[:,:,AXES])
    base=loss(a,(y,w,pars,z),"guided")
    if k in ("joint","vote","fit_vote"):return base,g
    truth=tensor(a["y"])[...,0]
    ref=tensor(a["ref"][:,::5])
    def rms(x):return (x.square().mean(-1)+1.e-12).sqrt()
    actual_cost=rms(truth-ref[:,None])*1000.
    costs=rms(projected[...,0]-ref[:,None,None])*1000.
    predicted=(w[:,:,None]*costs).sum(1)
    # Compare all 21 action pairs in each history, not only anchor deltas.
    l,r=torch.triu_indices(7,7,1)
    dc=predicted[:,l]-predicted[:,r]
    dt=actual_cost[:,l]-actual_cost[:,r]
    margin=F.smooth_l1_loss(torch.asinh(dc/3.),torch.asinh(dt/3.),beta=.5)
    # Crossed action and parameter intervention (each four rows share input commands).
    error=y[...,0]-truth
    action=(error[:,1:]-error[:,:1]).reshape(-1,4,6,40)
    interaction=rms((action[:,1:]-action[:,:1])/.02).mean()
    regret=actual_cost-actual_cost.amin(1,keepdim=True)
    probs=(-predicted/1.5).softmax(1)
    risk=(probs*torch.log1p(regret/2.)).sum(1).mean()
    # Extra weight on avoidable large mistakes without using held-out outcomes.
    tail=(probs*F.relu(regret-5.).clamp(max=40.)/10.).sum(1).mean()
    return base+.24*margin+.28*interaction+(.0 if k=="no_risk" else .24*(risk+tail)),g


def fit(x,c,k,s,smoke=False):
    configure(s)
    out=c/"private/models"
    out.mkdir(exist_ok=True)
    f=out/f"{k}_{s}.pt"
    if not smoke and f.with_suffix(".json").exists():load(c,k,s);return
    a=arrays(x,c,"fit" if k=="fit_vote" else "impact",smoke)
    cfg=tag(c,k,s)
    model=create()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    order=grouping(s);curve=[];bucket=[];start=0
    state=f.with_suffix(".state")
    if not smoke and state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=True)
        assert ck["cfg"]==cfg
        model.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"])
        curve=ck["curve"];start=ck["step"]
    for j in range(start,3 if smoke else STEPS):
        a0=slice_data(a,np.arange(8) if smoke else order[j])
        opt.zero_grad(set_to_none=True)
        obj,g=objective(c,a0,model,k)
        obj.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if smoke:
            assert bool(model.output[-1].weight.grad[1:].abs().sum()>0.)==(k in PHYS)
            assert model.output[-1].weight.grad[0].abs().sum()>0.
            assert model.mix[-1].weight.grad.abs().sum()>0.
        opt.step()
        bucket.append([obj.item(),norm.item(),g.mean().item(),a0.get("blocked",0.)])
        if (j+1)%128==0:
            curve.append([j+1,*np.mean(bucket,0).tolist()]);bucket=[]
            print(k,s,curve[-1],flush=True)
            tmp=f.with_suffix(".tmp")
            torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),curve=curve,cfg=cfg,step=j+1),tmp)
            tmp.replace(state)
    if smoke:
        print("PASS",k,"loss, vote, gate, correction gradients",flush=True)
        return
    torch.save(model.state_dict(),f)
    store_json(f.with_suffix(".json"),dict(sha=digest(f),cfg=cfg,curve=curve,state=digest(state),
               parameters=sum(t.numel() for t in model.parameters())))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("x",type=Path);cli.add_argument("c",type=Path)
    cli.add_argument("--worker",type=int);cli.add_argument("--workers",type=int,default=12)
    a=cli.parse_args()
    if a.worker is None:
        for k in MODES:fit(a.x,a.c,k,5101,True)
    else:
        for k,s in TASKS[a.worker::a.workers]:fit(a.x,a.c,k,s)
