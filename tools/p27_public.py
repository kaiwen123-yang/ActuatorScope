"""Disable one or both coupled operators in frozen P26 latent public-panel forecasts."""
from concurrent.futures import ProcessPoolExecutor
import argparse,json
from pathlib import Path
import numpy as np
import torch
from p26_public_long import normalize
import p26_public as old
from p26_public_score import inputs,sha,RES,PACK,read

CASES=["full","d","f","df","v","a","va"]


def branches(net,h):
    z=net.head(net.encoder(h)[0][:,-1]).view(len(h),net.n,18)
    target=z[:,:,:10]
    w=z[:,:,10:14].softmax(-1)
    f=.1+.89*z[:,:,14:15].sigmoid()
    vmax=.02+2.*z[:,:,15:16].sigmoid()
    amax=.01+1.5*z[:,:,16:17].sigmoid()
    start=.7*z[:,:,17:18].tanh()
    delays=torch.nn.functional.pad(target,(3,0)).unfold(-1,4,1).flip(-1)
    outputs=[];rate=[]
    for op in CASES:
        q=torch.zeros_like(w)
        filtered=q
        v=start
        values=[]
        for t in range(10):
            u=target[:,:,t:t+1] if op in ("d","df") else delays[:,:,t]
            filtered=u if op in ("f","df") else filtered+f*(u-filtered)
            request=filtered-q
            speed=request if "v" in op else vmax*torch.tanh(request/vmax)
            delta=speed-v
            if op=="full":
                rate.append(torch.stack([(w*(request.abs()>=vmax)).sum(-1),
                                         (w*(delta.abs()>=amax)).sum(-1)],-1))
            v=speed if "a" in op else v+amax*torch.tanh(delta/amax)
            q=q+v
            values.append((w*q).sum(-1))
        outputs.append(torch.stack(values,1))
    torch.testing.assert_close(outputs[0],net(h,"drive"),atol=0.,rtol=0.)
    return torch.stack(outputs,1).numpy(),torch.stack(rate,1).numpy()


@torch.inference_mode()
def one(task):
    args,name=task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=args.x/"private"/"external_long"
    meta=json.loads((RES/"p26_public_data.json").read_text())
    for k,t in meta["sources"].items():assert sha(args.source/k)==t
    signatures=dict(meta["fits"])
    data=[old.panel.make(r) for r in old.base.dataset(name,args)]
    ref=[r for r in read(folder/f"{name}.csv") if r["method"]=="drive"]
    index,lookup,groups=inputs(args.source)
    for v in data:
        for k in ("sha256","prefix_sha256","target_sha256","input_sha256"):
            assert lookup[name,v.key][k]==v.audit[k]
    packed=[]
    for split,train,test in old.panel.partitions(name,data):
        assert not set(r.audit["sha256"] for r in train)&set(r.audit["sha256"] for r in test)
        x,y,feature,scale=normalize(train)
        tx=feature(old.panel.cat(test,"seq"))
        for seed in old.SEEDS:
            tags={r["record"]:r["fit"] for r in ref if r["split"]==split and int(r["seed"])==seed}
            assert len(set(tags.values()))==1 and set(tags)=={r.key for r in test}
            tag=next(iter(tags.values()))
            f=folder/"fits"/(tag+".pt")
            assert sha(f)==signatures[tag]
            net=old.Bridge(x.shape[2],y.shape[2])
            net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
            net.eval()
            raw,rate=zip(*(branches(net,h) for h in tx.split(256)))
            pred=np.concatenate(raw)*scale
            duty=np.concatenate(rate)
            factor={"emps":1000.,"ced":1.}.get(name,1000.)
            k=0
            for r in test:
                chunk=pred[k:k+len(r.y)]
                frac=duty[k:k+len(r.y)].mean((0,1,2))
                err=(chunk-r.y[:,None])*factor
                change=(chunk-chunk[:,:1])*factor
                rmse=np.sqrt((err**2).mean((0,2,3)))
                diff=np.sqrt((change**2).mean((0,2,3)))
                k+=len(r.y)
                i=index.index((name,split,r.key))
                packed.append((i,seed,tag,rmse,diff,frac))
            assert k==len(tx)
        print("PASS",name,split,flush=True)
    return packed


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    jobs=[(a,k) for g in old.GROUPS for k in g]
    with ProcessPoolExecutor(a.jobs) as pool:
        shards=list(pool.map(one,jobs))
    result=np.full((430,3,16),np.nan);tags=set()
    for group in shards:
        for i,seed,tag,rmse,delta,rate in group:
            j=old.SEEDS.index(seed)
            assert np.isnan(result[i,j]).all()
            result[i,j]=np.r_[rmse,delta,rate]
            tags.add(tag)
    assert len(tags)==66 and np.isfinite(result).all()
    baseline=np.load(RES/PACK,allow_pickle=False)["scores"][:,4,:,0]
    np.testing.assert_allclose(result[:,:,0],baseline,rtol=2.e-6,atol=1.e-7)
    path=a.out/"p27_public.npz"
    assert not path.exists()
    np.savez_compressed(path,metrics=result)
    rec=dict(sha=sha(path),cases=CASES,seeds=list(old.SEEDS),fits=sorted(tags),
        parent=sha(RES/"p26_public_data.json"),code=sha(Path(__file__)))
    path.with_suffix(".json").write_text(json.dumps(rec,sort_keys=True,indent=2)+"\n")
    print("PASS 430 x 3 P26 public-panel comparisons")
