"""Post-hoc training-budget check on both P28 development roots. Never retune using new confirmation roots."""
import argparse,copy,gc,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from p28_fit import load,data,forward,history,loss,configure,SEEDS,slice_data,tensor
from p28_bank import get
from p28_eval import CODE,RES,simulate,norm,mean,cost,plain_integrate,altered
from p26_core import labels
from p19_bench import digest,store_json

NAMES=["base","vote1280","residual1280","joint1280"]
VIEWS=["first_dense","first_coarse","repeat_dense","repeat_coarse"]
VERSION={**CODE,Path(__file__).name:digest(Path(__file__))}


def extend(b,x,base,train,seed,ix,k):
    net=copy.deepcopy(base).train().requires_grad_(True)
    net.variant="vote" if k=="vote1280" else "joint"
    frozen=k=="residual1280"
    if frozen:
        net.requires_grad_(False)
        net.output[-1].requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001,weight_decay=0.)
    trace=[]
    for j,ids in enumerate(ix):
        s=slice_data(train,ids)
        pred,g=forward(x,s,net,j)
        if frozen:
            with torch.no_grad():
                w,_,gate=base(history(s),tensor(s["action"]))
                assert torch.equal(pred[1],w) and torch.equal(g,gate)
        objective=loss(s,pred,"guided")
        opt.zero_grad(set_to_none=True);objective.backward()
        if frozen:
            for r in net.output[-1].parameters():r.grad[0]=0.
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%64==0:
            trace.append([1024+j+1,objective.item()])
            print(seed,k,j+1,flush=True)
    f=b/"private/extension"/f"{k}_{seed}.pt"
    assert not f.exists()
    torch.save(net.state_dict(),f)
    rec=dict(name=k,seed=seed,trace=trace,order=hashlib.sha256(ix.tobytes()).hexdigest(),
          sha=digest(f),code=VERSION)
    store_json(f.with_suffix(".json"),rec)
    return net.eval(),rec


@torch.inference_mode()
def predict(d,root,u,models):
    z=simulate(d,u,1)
    h=history(dict(u,hist=z["hist"]))
    paths=z["pilot"]
    prior=mean(norm(h["prior"]),paths)
    ans=[]
    for k,net in models.items():
        w,par,g=net(h,tensor(z["action"]))
        v=paths
        if net.variant!="vote":
            v=np.concatenate([paths[:,:4],plain_integrate(root,u,altered(u["extra"],par.numpy()))],1)
        y=prior+g.double().numpy()[...,None]*(mean(norm(w),v)-prior)
        ans.append((y,cost(y,u["ref"]).argmin(1)))
    return ans


def one(args):
    x,d,b,seed=args
    configure(seed)
    base,orig=load(b,"pairvote",seed)
    base.train().requires_grad_(False)
    train=data(x,d,b,"pairvote")
    ix=(np.random.default_rng(seed+281221).permutation(1024)[:,None]*8+np.arange(8)).reshape(256,32)
    np.testing.assert_array_equal(np.sort(ix.ravel()),np.arange(8192))
    models={"base":base};receipts=[]
    for k in NAMES[1:]:
        net,r=extend(b,x,base,train,seed,ix,k)
        models[k]=net;receipts.append(r)
    base.eval()
    del train
    gc.collect()
    metrics=[];choices=[]
    for panel in VIEWS:
        out=[];picks=[]
        for j in range(0,256,32):
            root,k,a,bank=get(x,d,b,panel,j)
            a.update(extra=bank["pair_extra"],errors=bank["pair_errors"])
            p=[predict(d,root,slice_data(a,slice(t,t+16)),models) for t in range(0,256,16)]
            target=labels(root,k,j)
            for i,batch in enumerate(p):
                lab=slice_data(target,slice(i*16,i*16+16))
                score=[]
                for y,dec in batch:
                    err=y-lab["y"]
                    diff=1000.*(err[:,1:,:,0]-err[:,:1,:,0])
                    q,u,v=np.sqrt((err**2).mean((1,2))).T
                    regret=lab["score"][np.arange(16),dec]-lab["score"].min(1)
                    score.append(np.column_stack([np.sqrt((diff**2).mean((1,2))),q*1000.,u,v,regret]))
                out.append(np.stack(score));picks.append(np.stack([k[1] for k in batch]))
        metrics.append(np.concatenate(out,1));choices.append(np.concatenate(picks,1))
        print(seed,panel,flush=True)
    return np.stack(metrics),np.stack(choices),receipts


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b"):p.add_argument(k,type=Path)
    a=p.parse_args()
    (a.b/"private/extension").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        r=list(pool.map(one,[(a.x,a.d,a.b,s) for s in SEEDS]))
    v=np.stack([t[0] for t in r],1);picks=np.stack([t[1] for t in r],1)
    old=np.load(RES/"p28_world.npz",allow_pickle=False)
    np.testing.assert_array_equal(old["picks"][:,:,5],picks[:,:,0])
    np.testing.assert_allclose(old["individual"][:,:,5],v[:,:,0][:,:,:,[0,4]],atol=3.e-5,rtol=3.e-6)
    path=a.b/"export/p28_extension.npz"
    np.savez_compressed(path,metrics=v.astype("f"),picks=picks.astype("u1"))
    store_json(path.with_suffix(".json"),dict(sha=digest(path),panels=VIEWS,code=VERSION,names=NAMES,
       seeds=list(SEEDS),models=sum([z[2] for z in r],[]),source=digest(RES/"p28_world.json"),hardware=False))
    print("PASS full warm start, same extra pass")
