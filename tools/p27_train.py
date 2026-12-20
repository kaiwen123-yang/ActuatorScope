"""P27 within-budget ablations. Four passes over 1,024 whole simulated training parents."""
import argparse,hashlib,time,json
from pathlib import Path
import torch
import numpy as np
from p19_bench import store_json,digest
from p26_model import slice_data,loss,tensor
from p26_train import configure
from p26_paired import grouping
from p27_model import ActionWorld,history,forward,teacher,MODES,SEEDS,STEPS,array
from p27_features import CODE

HERE=Path(__file__).resolve().parent
SCRIPTS={**CODE,**{p.name:digest(p) for p in (HERE/"p27_model.py",Path(__file__))}}


def signature(d):
    return hashlib.sha256("".join(digest(d/"features"/f"train_{j:04d}.json")
                                  for j in range(0,1024,32)).encode()).hexdigest()


def fit(root,d,a,mode,seed,test=False):
    configure(seed)
    net=ActionWorld(mode)
    oracle=teacher(root,mode,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    start=0;trace=[]
    seq=grouping(seed)
    name=f"{mode}_{seed}"
    out=d/"private"/"fits"/name
    cfg=dict(name=mode,seed=seed,code=SCRIPTS,order=hashlib.sha256(seq.tobytes()).hexdigest(),
             steps=STEPS,train=19122001,inputs=signature(d))
    if not test:
        out.mkdir(parents=True,exist_ok=True)
        if (out/"done.json").exists():
            rec=json.loads((out/"done.json").read_text())
            assert rec["cfg"]==cfg and rec["sha"]==digest(out/"final.pt")
            print("cached",name,flush=True)
            return
        if (out/"resume.pt").exists():
            ck=torch.load(out/"resume.pt",weights_only=True,map_location="cpu")
            assert ck["cfg"]==cfg
            net.load_state_dict(ck["net"]);opt.load_state_dict(ck["opt"])
            start=ck["step"];trace=ck["trace"]
    group=[];t0=time.monotonic()
    for j in range(start,3 if test else STEPS):
        r=slice_data(a,seq[j,:8] if test else seq[j])
        net.train()
        opt.zero_grad(set_to_none=True)
        y,g=forward(root,r,net,j,oracle)
        v=loss(r,y,"guided")
        v.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if test and j==2:
            assert net.embed.weight.grad.abs().sum().item()>0
            if mode not in ("static","no_action"):
                assert net.request[0].weight.grad.abs().sum()>0
            if mode=="vote":assert net.output[-1].weight.grad[1:].abs().sum()==0
            if mode=="locked":assert net.output[-1].weight.grad[0].abs().sum()==0
        opt.step()
        with torch.no_grad():
            group.append([v.item(),norm.item(),g.mean().item(),g.std().item(),y[1][:,4:].sum(1).mean().item()])
        if (j+1)%64==0:
            trace.append([j+1,*np.mean(group,axis=0).tolist()])
            group=[]
            print(name,j+1,[round(v,5) for v in trace[-1][1:]],round(time.monotonic()-t0,1),flush=True)
            torch.save(dict(cfg=cfg,trace=trace,net=net.state_dict(),opt=opt.state_dict(),step=j+1),out/"resume.tmp")
            (out/"resume.tmp").replace(out/"resume.pt")
    if test:
        with torch.no_grad():
            net.eval()
            h=history(r)
            frozen=oracle(h)[0] if oracle is not None else None
            acts=tensor(r["action"])
            w,z,g=net(h,acts,frozen)
            shuffled=acts[:,[6,3,4,0,1,5,2]].clone()
            wx,zx,gx=net(h,shuffled,frozen)
            torch.testing.assert_close(wx,w,atol=0,rtol=0)
            torch.testing.assert_close(zx,z,atol=0,rtol=0)
            torch.testing.assert_close(gx,g[:,[6,3,4,0,1,5,2]],atol=1e-6,rtol=1e-6)
            other=acts.clone()
            other[:,:,23:]=0.
            torch.testing.assert_close(net(h,other,frozen)[2][:,:,:23],g[:,:,:23],atol=0,rtol=0)
            if mode not in ("static","no_action"):assert (net(h,other,frozen)[2]-g).abs().max()>1.e-7
            if mode=="no_action":torch.testing.assert_close(g,g[:,:1,:1].expand_as(g))
            # Future plan arrays, evaluation reference and labels are not posterior inputs.
            poisoned=dict(r)
            for k in ("gain","plan","theta","y"):poisoned[k]=np.full_like(r[k],np.nan)
            w1,z1,g1=net(history(poisoned),acts,frozen)
            for u0,u1 in zip([w,z,g],[w1,z1,g1]):torch.testing.assert_close(u0,u1,rtol=0,atol=0)
        print("PASS",mode,"causality, gradient and order",flush=True)
        return
    torch.save(net.state_dict(),out/"final.pt")
    store_json(out/"done.json",dict(cfg=cfg,history=trace,sha=digest(out/"final.pt"),
               params=sum(p.numel() for p in net.parameters())))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path);cli.add_argument("d",type=Path)
    cli.add_argument("--test",action="store_true")
    cli.add_argument("--worker",type=int);cli.add_argument("--workers",type=int,default=6)
    a=cli.parse_args()
    configure(SEEDS[0])
    arrays=array(a.root,a.d)
    if a.test:
        for k in MODES:fit(a.root,a.d,arrays,k,SEEDS[0],True)
    else:
        assert 0<=a.worker<a.workers
        tasks=[(k,s) for k in MODES for s in SEEDS]
        for k,s in tasks[a.worker::a.workers]:fit(a.root,a.d,arrays,k,s)
