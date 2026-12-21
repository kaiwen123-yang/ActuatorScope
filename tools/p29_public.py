"""Evaluate movement-amplitude aggregation on recorded single suffixes. No counterfactual labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json
import numpy as np
import torch
from p26_public_long import normalize
import p26_public as base
from p26_public_score import read,inputs,RES,sha
from p19_bench import store_json

FIELDS=["mae_mean","mae_cost","bias_mean","bias_cost","gap","mean_true",
        "tp_mean","fp_mean","tp_cost","fp_cost","positives","cases","rmse"]


def forecast(net,x):
    z=net.head(net.encoder(x)[0][:,-1]).view(len(x),net.n,18)
    target=z[:,:,:10]
    w=z[:,:,10:14].softmax(-1)
    f=.1+.89*z[:,:,14:15].sigmoid()
    vm=.02+2.*z[:,:,15:16].sigmoid()
    am=.01+1.5*z[:,:,16:17].sigmoid()
    v=.7*z[:,:,17:18].tanh()
    q=torch.zeros_like(w);filtered=q
    delayed=torch.nn.functional.pad(target,(3,0)).unfold(-1,4,1).flip(-1)
    positions=[]
    for t in range(10):
        filtered=filtered+f*(delayed[:,:,t]-filtered)
        speed=vm*torch.tanh((filtered-q)/vm)
        v=v+am*torch.tanh((speed-v)/am)
        q=q+v
        positions.append(q)
    y=torch.stack(positions,1)
    prediction=(w[:,None]*y).sum(-1)
    torch.testing.assert_close(prediction,net(x,"drive"),atol=0.,rtol=0.)
    avg=torch.sqrt(prediction.square().mean(1))
    each=(w*torch.sqrt(y.square().mean(1))).sum(-1)
    assert (each>=avg-3.e-6*(1.+avg)).all()
    return prediction.numpy(),avg.numpy(),each.numpy()


@torch.inference_mode()
def one(job):
    args,ds=job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=args.x/"private/external_long"
    old=json.loads((RES/"p26_public_data.json").read_text())
    assert all(sha(args.source/k)==v for k,v in old["sources"].items())
    signatures=dict(old["fits"])
    data=[base.panel.make(r) for r in base.base.dataset(ds,args)]
    refs=[r for r in read(folder/f"{ds}.csv") if r["method"]=="drive"]
    idx,lookup,groups=inputs(args.source)
    for r in data:
        for k in ("sha256","prefix_sha256","input_sha256","target_sha256"):
            assert lookup[ds,r.key][k]==r.audit[k]
    result=[]
    for split,train,test in base.panel.partitions(ds,data):
        assert not set(r.audit["sha256"] for r in train)&set(r.audit["sha256"] for r in test)
        x,y,fn,scale=normalize(train)
        thresh=np.quantile(np.sqrt((base.panel.cat(train,"y")**2).mean(1)),.9,axis=0)
        feat=fn(base.panel.cat(test,"seq"))
        for seed in base.SEEDS:
            tags={r["record"]:r["fit"] for r in refs if r["split"]==split and int(r["seed"])==seed}
            assert len(set(tags.values()))==1 and set(tags)=={t.key for t in test}
            tag=next(iter(tags.values()))
            f=folder/"fits"/(tag+".pt");assert sha(f)==signatures[tag]
            net=base.Bridge(x.shape[2],y.shape[2])
            net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"));net.eval()
            parts=[forecast(net,h) for h in feat.split(256)]
            pred,avg,each=[np.concatenate(p)*scale for p in zip(*parts)]
            start=0
            factor=1. if ds=="ced" else 1000.
            for r in test:
                sl=slice(start,start+len(r.y));start+=len(r.y)
                truth=np.sqrt((r.y**2).mean(1));big=truth>thresh
                x1,x2=avg[sl],each[sl]
                per=[np.abs(x1-truth).mean(),np.abs(x2-truth).mean(),(x1-truth).mean(),
                     (x2-truth).mean(),(x2-x1).mean(),truth.mean()]
                stat=[v*factor for v in per]
                for t in (x1,x2):
                    stat.extend([int(((t>thresh)&big).sum()),int(((t>thresh)&~big).sum())])
                stat.extend([int(big.sum()),big.size,factor*np.sqrt(((pred[sl]-r.y)**2).mean())])
                result.append((idx.index((ds,split,r.key)),seed,stat,tag))
            assert start==len(feat)
        print("PASS",ds,split,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","source","c"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=3)
    a=p.parse_args();a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    with ProcessPoolExecutor(a.jobs) as workers:
        parts=list(workers.map(one,[(a,k) for g in base.GROUPS for k in g]))
    out=np.full((430,3,len(FIELDS)),np.nan);tags=set()
    for part in parts:
        for idx,seed,row,tag in part:
            j=base.SEEDS.index(seed)
            assert np.isnan(out[idx,j]).all()
            out[idx,j]=row;tags.add(tag)
    assert len(tags)==66 and np.isfinite(out).all()
    np.testing.assert_allclose(out[:,:,-1],np.load(RES/"p26_public_data.npz",allow_pickle=False)["scores"][:,4,:,0],
        rtol=2.e-6,atol=1.e-7)
    f=a.c/"export/p29_public.npz"
    assert not f.exists()
    np.savez_compressed(f,value=out)
    store_json(f.with_suffix(".json"),dict(sha=sha(f),code=sha(Path(__file__)),seeds=list(base.SEEDS),
        fields=FIELDS,models=sorted(tags),source=sha(RES/"p26_public_data.json")))
    print("PASS 430 files by split x three seeds")
