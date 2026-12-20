"""P26 CPU training. Reproducible final steps, no time budget, no validation checkpoint selection."""
import argparse
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from p19_bench import store_json
from p26_model import (World,SEEDS,MODES,WIDTH,STEPS,observed,physical,loss,slice_data,
                       plain_integrate,train_arrays,batch,labels,tensor,CODE,HERE,digest)

CODE={**CODE,**{p.name:digest(p) for p in (Path(__file__),HERE/"p26_model.py",HERE/"p26_data.py")}}


def order(seed):
    rng=np.random.default_rng(seed+262000)
    # Every training history exactly once. Eight randomized traversals with one row per parent.
    draw=np.stack([rng.permutation(8) for _ in range(1024)])
    seq=np.concatenate([8*idx+draw[idx,k] for k in range(8)
                        for idx in [rng.permutation(1024)]]).reshape(STEPS,32)
    np.testing.assert_array_equal(np.sort(seq.ravel()),np.arange(8192))
    assert all(len(set(x//8))==32 for x in seq)
    return seq


def configure(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def preflight(root):
    a=batch(root,"train",0)
    a=slice_data(a,slice(0,16))
    a["base"]=plain_integrate(root,a,a["p"],stride=5)
    a.update(slice_data(labels(root,"train",0),slice(0,16)))
    for mode in MODES:
        configure(5101)
        net=World(mode)
        x=observed(a)
        ps=physical(root,a,x,net)
        h=ps[3]
        h.retain_grad()
        l=loss(a,ps,mode)
        l.backward()
        assert torch.isfinite(l) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        assert net.output[-1].weight.grad.abs().sum()>0
        if mode!="vote":assert (h.grad.abs().sum((0,1))>0).all()
        else:assert net.output[-1].weight.grad[1:].abs().sum()==0
        # A real step is necessary to test the encoder, since the last layer starts at zero.
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        torch.optim.AdamW(net.parameters(),lr=.001).step()
        net.zero_grad()
        loss(a,physical(root,a,x,net),mode).backward()
        assert net.embed.weight.grad.norm()>0
        with torch.no_grad():
            now=net(x)
            # Explicitly poison future observations, labels and menu.
            poison=dict(a)
            for k in ["plan","gain","y","theta","ref"]:
                poison[k]=np.full_like(poison[k],np.nan)
            for u,v in zip(now,net(observed(poison))):
                torch.testing.assert_close(u,v,rtol=0,atol=0)
            assert torch.isfinite(now[0]).all()
        print("PASS gradient, update, no future",mode,flush=True)


def fit(root,arrays,sig,mode,seed):
    out=root/"private"/"fits"/f"{mode}_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    seq=order(seed)
    cfg=dict(code=CODE,mode=mode,seed=seed,order=hashlib.sha256(seq.tobytes()).hexdigest(),steps=STEPS,
             inputs=sig,train=19122001)
    marker=out/"done.json"
    if marker.exists():
        m=json.loads(marker.read_text())
        assert m["cfg"]==cfg and digest(out/"final.pt")==m["sha"]
        return
    configure(seed)
    net=World(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    checkpoint=out/"resume.pt"
    start=0; log=[]
    if checkpoint.exists():
        d=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert d["cfg"]==cfg
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        start,log=d["step"],d["log"]
    t=time.monotonic()
    chunk=[]
    for j in range(start,STEPS):
        a=slice_data(arrays,seq[j])
        net.train()
        opt.zero_grad(set_to_none=True)
        forecast=physical(root,a,observed(a),net)
        v=loss(a,forecast,mode)
        v.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        assert torch.isfinite(v)
        chunk.append((v.item(),norm.item()))
        if (j+1)%32==0:
            log.append([j+1,*np.mean(chunk,axis=0).tolist()])
            chunk=[]
            print(mode,seed,j+1,log[-1][1:],round(time.monotonic()-t,1),flush=True)
            torch.save(dict(cfg=cfg,step=j+1,net=net.state_dict(),opt=opt.state_dict(),log=log),out/"resume.tmp")
            (out/"resume.tmp").replace(checkpoint)
    torch.save(net.state_dict(),out/"final.pt")
    store_json(marker,dict(cfg=cfg,history=log,sha=digest(out/"final.pt"),
                           parameters=sum(v.numel() for v in net.parameters())))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("--worker",type=int,choices=range(5))
    cli.add_argument("--test",action="store_true")
    a=cli.parse_args()
    configure(5101)
    if a.test:
        preflight(a.root)
        return
    assert a.worker is not None
    sig=hashlib.sha256("".join(digest(a.root/k/f) for k in ("train","bank") for j in range(0,1024,32)
                      for f in [("batch_" if k=="train" else "train_")+f"{j:04d}.json"]).encode()).hexdigest()
    arrays=train_arrays(a.root,a.source)
    print("PASS 1024 parents 8192 training examples",a.worker,flush=True)
    for seed in SEEDS:
        fit(a.root,arrays,sig,MODES[a.worker],seed)


if __name__=="__main__":
    main()
