"""Train the P12 neural comparisons in three resumable, deterministic sample streams."""
import json
import argparse
from pathlib import Path
import time
import torch
import numpy as np
from p11_family import WORK,ROOT,digest,load
from p11_train import batches,checkpoint,fingerprint
from p11_dag import record,locked,now
from fork.data import tensors
from fork.p12_model import VARIANTS,Router,build,costs,objective

RUN = ROOT/"local/p12/train"
SEEDS = (5101,5102,5103)
STEPS = 2560
EVERY = 128


def signature():
    return dict(source=fingerprint(),model=digest(ROOT/"tools/fork/p12_model.py"),
                train=digest(Path(__file__)),torch=str(torch.__version__),steps=STEPS,every=EVERY)


def data(split):
    assert split in ("train","validation","pilot")
    raw = tensors(split,"cuda",True)
    ref = torch.tensor(1000*load(split)["ref"],dtype=torch.float32,device="cuda")
    return raw[:-1],(raw[-1],ref)


def tests():
    torch.manual_seed(5101)
    raw,labels = data("pilot")
    x = [a[:6] for a in raw]
    truth,ref = [a[:6] for a in labels]
    for kind in VARIANTS:
        m = Router(kind).cuda()
        d = build(x,kind)
        out = m(*d)
        loss = objective(out,truth,ref,kind)
        loss.backward()
        grads = torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        assert torch.isfinite(grads) and grads>0
        with torch.no_grad():
            ids = [0,4,4,0,3,2,1,6,5]
            changed = [*d[:4],*(v[:,:,ids] for v in d[4:])]
            duplicate = m(*changed)
            torch.testing.assert_close(duplicate[0],out[0][:,ids],atol=.0005,rtol=1e-5)
            torch.testing.assert_close(duplicate[2],out[2])
            poison = [a.clone() for a in x]
            bad = x[0][...,4]>0
            poison[4].masked_fill_(bad[:,None,:,None],float("nan"))
            poison[5].masked_fill_(bad[:,None,:,None,None],float("nan"))
            for i in (1,2,5):
                poison[0][...,i].masked_fill_(bad,float("nan"))
            torch.testing.assert_close(m(*build(poison,kind))[0],out[0])
            # Change physical tape only after tick 79. Cost may change, earlier
            # predictions and mechanism weights must not change.
            late = [a.clone() for a in x]
            late[6][:,:,2,8:] *= -3.
            late[7][:,:,2,8:] += 1.
            late[8][:,:,2,80:] += 30.
            p = m(*build(late,kind))
            torch.testing.assert_close(p[0][:,:,:80],out[0][:,:,:80])
            torch.testing.assert_close(p[2],out[2])
            assert (p[0][:,2,80:]-out[0][:,2,80:]).abs().max()>1.
            D = out[0][:,:,None]-out[0][:,None,:]
            torch.testing.assert_close(D[:,:,1]+D[:,1,2:3],D[:,:,2],atol=2e-4,rtol=1e-6)
        print(kind,"loss",loss.item(),"grad",grads.item(),flush=True)
    print("PASS all 12 variants, 9-candidate rearrangement, invalid packets and prefix")


@torch.inference_mode()
def predictions(model,d):
    ys,js,ws = [],[],[]
    for i in range(0,len(d[0]),64):
        x = [a[i:i+64] for a in d]
        result = model(*x[:-2])
        ys.append(result[0])
        js.append(costs(result,x[-1],model.kind))
        ws.append(result[2])
    return [torch.cat(t).cpu().numpy() for t in (ys,js,ws)]


def metrics(y,j,target,ref):
    err = y-target
    norm = lambda x:np.sqrt(np.mean(x**2,axis=-1))
    delta = norm(err[:,1:]-err[:,:1]).mean()
    truth = norm(target-ref[:,None])
    pick = j.argmin(1)
    return float(norm(err).mean()),float(delta),float((truth[np.arange(len(j)),pick]-truth.min(1)).mean())


def train(kind,seed,datasets,sig,path):
    idx = batches(seed,STEPS)
    assert (np.diff(np.sort(idx//8,axis=1),axis=1)>0).all()
    assert (np.bincount(idx.ravel())==20).all()
    import hashlib
    conf = dict(sig,kind=kind,seed=seed,sample=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest())
    tag = path/"train.done"
    if tag.exists():
        state = json.loads(tag.read_text())
        assert state["config"]==conf and state["exit"]==0
        assert all(digest(path/name)==sha for name,sha in state["hashes"].items())
        print("reuse",path.name,flush=True)
        return
    torch.manual_seed(seed)
    m = Router(kind).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.00055,weight_decay=.005,fused=True,capturable=True)
    last,best = path/"last.pt",path/"best.pt"
    curve,begin,top,elapsed = [],0,float("inf"),0.
    if last.exists():
        state = torch.load(last,map_location="cuda",weights_only=True)
        assert state["config"]==conf
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        curve,begin,top,elapsed = (state[k] for k in ("curve","step","top","elapsed"))
    torch.cuda.reset_peak_memory_stats()
    tr,va = [build(r,kind)+t for r,t in datasets]
    target,ref = [a.cpu().numpy() for a in va[-2:]]
    schedule = torch.as_tensor(idx,device="cuda")
    batch = torch.zeros(32,dtype=torch.long,device="cuda")
    def step():
        opt.zero_grad(set_to_none=True)
        block = [torch.index_select(a,0,batch) for a in tr]
        v = objective(m(*block[:-2]),block[-2],block[-1],kind)
        v.backward()
        g = torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        opt.step()
        return torch.stack((v.detach(),g.detach()))
    graph = None
    tick = time.monotonic()
    for i in range(begin,STEPS):
        batch.copy_(schedule[i])
        if i-begin<6:
            stats = step()
        elif graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stats = step()
            graph.replay()
        else:
            graph.replay()
        k = i+1
        if k%EVERY==0:
            lv,grad = stats.tolist()
            y,j,w = predictions(m,va)
            p,d,r = metrics(y,j,target,ref)
            if not np.isfinite(p+d+r+lv+grad):
                raise FloatingPointError(k)
            elapsed += time.monotonic()-tick
            merit = p+1.5*d
            curve.append(dict(step=k,position=p,delta=d,regret=r,loss=lv,gradient=grad,
                              seconds=elapsed,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            if merit<top:
                top = merit
                checkpoint(best,dict(model=m.state_dict(),config=conf,step=k))
                np.savez(path/"preselected.npz",y=y,j=j,w=w)
            checkpoint(last,dict(model=m.state_dict(),opt=opt.state_dict(),curve=curve,step=k,
                                 config=conf,top=top,elapsed=elapsed))
            record(path/"heartbeat.json",dict(config=conf,step=k,updated=now(),hardware=False))
            if k%512==0:
                print(kind,seed,k,"pos",round(p,4),"effect",round(d,4),"loss",round(r,5),flush=True)
            tick = time.monotonic()
    # Primary readout is always the final step, never selected on validation.
    y,j,w = predictions(m,va)
    np.savez(path/"final.npz",y=y,j=j,w=w)
    assert {int(x["step"]) for x in opt.state_dict()["state"].values()}=={STEPS}
    record(path/"curve.json",curve)
    files = [best,last,path/"curve.json",path/"preselected.npz",path/"final.npz"]
    record(tag,dict(config=conf,exit=0,step=STEPS,parents=512,eval_parents=128,hardware=False,
               hashes={p.name:digest(p) for p in files},parameters=sum(p.numel() for p in m.parameters()),
               best_step=torch.load(best,map_location="cpu",weights_only=True)["step"],ended=now()))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=SEEDS)
    cli.add_argument("--test",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.test:
        tests()
        return
    assert args.seed in SEEDS
    sig = signature()
    datasets = [data("train"),data("validation")]
    errors = []
    for kind in VARIANTS:
        path = RUN/f"{kind}_{args.seed}"
        with locked(path):
            try:
                train(kind,args.seed,datasets,sig,path)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                record(path/("failed_"+str(time.time_ns())+".json"),dict(error=repr(exc),updated=now()))
                errors.append(kind)
        torch.cuda.empty_cache()
    if errors:
        raise SystemExit(str(errors))


if __name__=="__main__":
    main()
