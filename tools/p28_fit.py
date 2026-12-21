"""P28C/D. Same eight worlds, order and training budget. Last quarter of stage freezes the vote."""
from pathlib import Path
import argparse,json,hashlib,copy,time
import torch
import numpy as np
from p28_bank import get,TAG
from p27_train import SCRIPTS
from p26_model import slice_data,tensor,loss,SEEDS,altered,plain_integrate
from p27_model import history,forward,ActionWorld,STEPS
from p26_train import configure
from p26_paired import grouping
from p26_core import labels
from p19_bench import digest,store_json

MODES=("stage","joint","alternate","pairvote","fitvote")
TASKS=[(k,s) for k in MODES for s in SEEDS]
SIG={**TAG,**SCRIPTS,Path(__file__).name:digest(Path(__file__))}
VOTES=("pairvote","fitvote")


def stamp(b):
    return hashlib.sha256("".join(digest(b/"cache"/f"train_{i:04d}.json")
                                  for i in range(0,1024,32)).encode()).hexdigest()


def data(x,d,b,mode,check=False):
    key="fit" if mode=="fitvote" else "pair"
    parts=[]
    for j in range(0,32 if check else 1024,32):
        root,k,a,bank=get(x,d,b,"train",j)
        y=labels(root,k,j)
        t={z:a[z] for z in ("rx","p","w","info","plan","gain")}
        t.update({z:bank[key+"_"+z] for z in ("extra","errors","hist","action","pilot")})
        t.update(y=y["y"],theta=y["theta"])
        assert t["pilot"].shape==(256,8,7,40,3)
        parts.append(t)
    return {k:np.concatenate([t[k] for t in parts]) for k in parts[0]}


def configuration(mode,seed,b):
    return dict(task=mode,seed=seed,train=19122001,steps=STEPS,code=SIG,data=stamp(b),
                order=hashlib.sha256(grouping(seed).tobytes()).hexdigest())


def load(b,mode,seed):
    f=b/"private/fit"/f"{mode}_{seed}.pt"
    r=json.loads(f.with_suffix(".json").read_text())
    assert r["cfg"]==configuration(mode,seed,b) and r["sha"]==digest(f) and r["trace"][-1][0]==1024
    net=ActionWorld("vote" if mode in VOTES else "joint")
    net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return net.eval(),r


def phase(mode,j):
    if mode in VOTES:return "vote"
    if mode=="stage":return "vote" if j<768 else "residual"
    if mode=="alternate":return "residual" if (j//64)%2 else "weights"
    return "both"


def fit(x,d,b,mode,seed,smoke=False):
    configure(seed)
    a=data(x,d,b,mode,smoke)
    folder=b/"private/fit"
    folder.mkdir(exist_ok=True)
    dest=folder/f"{mode}_{seed}.pt"
    cfg={} if smoke else configuration(mode,seed,b)
    if not smoke and dest.with_suffix(".json").exists():load(b,mode,seed);return
    if not smoke:assert not dest.exists()
    net=ActionWorld("joint")
    head=net.output[-1]
    # Common zero correction at initialization, including the frozen nominal path.
    with torch.no_grad():
        head.weight[1:]=0.;head.bias[1:]=0.
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    phys=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=0.)
    trace=[];segment=[]
    seq=grouping(seed);t0=time.monotonic()
    frozen=None
    for j in ([0,1,64,65,768,769] if smoke else range(STEPS)):
        kind=phase(mode,j)
        if mode=="stage" and j==768:
            frozen=copy.deepcopy(net).train().requires_grad_(False)
        update=kind=="residual"
        net.variant="vote" if kind=="vote" else "joint"
        net.requires_grad_(not update)
        head.requires_grad_(True)
        net.zero_grad(set_to_none=True)
        sample=slice_data(a,np.arange(8) if smoke else seq[j])
        pred,g=forward(x,sample,net,j)
        if frozen is not None:
            with torch.no_grad():
                w,_,gate=frozen(history(sample),tensor(sample["action"]))
                assert torch.equal(g,gate) and torch.equal(pred[1],w), (j,(g-gate).abs().max(),(pred[1]-w).abs().max())
        obj=loss(sample,pred,"guided")
        obj.backward()
        if update:
            for p in head.parameters():p.grad[0]=0.
        elif kind=="weights":
            for p in head.parameters():p.grad[1:]=0.
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if kind=="weights":
            keep=[q.detach()[1:].clone() for q in head.parameters()]
        (phys if update else opt).step()
        if kind=="weights":
            with torch.no_grad():
                for q,v in zip(head.parameters(),keep):q[1:]=v
        if smoke:
            assert np.isfinite(obj.item())
            if kind=="vote":assert not head.weight.grad[1:].any()
            if kind in ("residual","both"):assert head.weight.grad[1:].abs().sum()>0.
            continue
        segment.append([obj.item(),norm.item(),g.mean().item()])
        if (j+1)%64==0:
            trace.append([j+1,kind,*np.mean(segment,axis=0).tolist()])
            segment=[]
            print(mode,seed,trace[-1],round(time.monotonic()-t0,1),flush=True)
            tmp=dest.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(),cfg=cfg,opt=opt.state_dict(),phys=phys.state_dict(),
                            trace=trace,step=j+1),tmp)
            tmp.replace(dest.with_suffix(".state"))
    if smoke:
        print("PASS",mode,"matched dimensions and branch gradients");return
    torch.save(net.state_dict(),dest)
    store_json(dest.with_suffix(".json"),dict(cfg=cfg,sha=digest(dest),trace=trace,
                        nparam=sum(q.numel() for q in net.parameters()),resume=digest(dest.with_suffix(".state"))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b"):p.add_argument(k,type=Path)
    p.add_argument("--worker",type=int,choices=range(len(TASKS)))
    a=p.parse_args()
    if a.worker is None:
        for k in MODES:fit(a.x,a.d,a.b,k,5101,True)
    else:fit(a.x,a.d,a.b,*TASKS[a.worker])
