"""Transfer amplitude calibration on P11 real development records. No future commands."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import torch
import numpy as np
from p29_public import base,inputs,read,forecast,normalize,sha,RES,store_json
from p26_score import ROOT

NAMES=["mean","expected","adjust_mean","adjust_expected","joint","same_alarm"]
FIELDS=["mae","bias","tp","fp","positive","total"]


def mapping(x,y,test):
    # Per-axis robust (Huber IRLS) affine fit. No parameters shared across test files.
    n,d=y.shape
    z=np.empty((len(test),d))
    for j in range(d):
        a=x[:,j].astype(float);b=y[:,j].astype(float)
        mu=a.mean(0);sd=a.std(0).clip(1.e-8)
        a=np.column_stack([np.ones(n),(a-mu)/sd])
        v=np.column_stack([np.ones(len(test)),(test[:,j]-mu)/sd])
        pen=np.eye(a.shape[1])*n*.001;pen[0,0]=0.
        w=np.ones(n)
        for _ in range(5):
            beta=np.linalg.solve((a.T*w)@a+pen,(a.T*w)@b)
            e=abs(b-a@beta)
            tau=max(1.e-8,np.median(e)*1.5)
            w=np.minimum(1.,tau/np.maximum(e,1.e-10))
        z[:,j]=v@beta
    return np.maximum(0.,z)


def calibrate(train,y,test,threshold):
    avg,each=train
    q1,q2=test
    a=mapping(avg[...,None],y,q1[...,None])
    b=mapping(each[...,None],y,q2[...,None])
    both=mapping(np.stack([avg,each-avg],-1),y,np.stack([q1,q2-q1],-1))
    # Match the number of threshold exceedances on training axes only, up to ties.
    cut=[]
    for j in range(avg.shape[1]):
        n=int((avg[:,j]>threshold[j]).sum())
        v=np.sort(each[:,j].astype(float))
        cut.append(v[-1] if n==0 else ((v[-n]+v[-n-1])/2. if n<len(v) else -1.))
    return [q1,q2,a,b,both,q2],[threshold]*5+[np.array(cut)]


@torch.inference_mode()
def one(job):
    args,ds=job
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    folder=args.x/"private/external_long"
    old=json.loads((RES/"p26_public_data.json").read_text())
    assert all(sha(args.source/k)==v for k,v in old["sources"].items())
    signatures=dict(old["fits"])
    rows=[base.panel.make(r) for r in base.base.dataset(ds,args)]
    refs=[r for r in read(folder/f"{ds}.csv") if r["method"]=="drive"]
    index,lookup,_=inputs(args.source)
    for r in rows:
        for k in ("sha256","prefix_sha256","input_sha256","target_sha256"):
            assert lookup[ds,r.key][k]==r.audit[k]
    result=[]
    for split,train,test in base.panel.partitions(ds,rows):
        assert not set(r.audit["sha256"] for r in train)&set(r.audit["sha256"] for r in test)
        x,y,fn,scale=normalize(train)
        label=np.sqrt((base.panel.cat(train,"y")**2).mean(1))
        bound=np.quantile(label,.9,axis=0)
        new=fn(base.panel.cat(test,"seq"))
        for s in base.SEEDS:
            tags={r["record"]:r["fit"] for r in refs if r["split"]==split and int(r["seed"])==s}
            assert len(set(tags.values()))==1 and set(tags)=={q.key for q in test}
            tag=next(iter(tags.values()))
            f=folder/"fits"/(tag+".pt")
            assert sha(f)==signatures[tag]
            net=base.Bridge(x.shape[2],y.shape[2])
            net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True));net.eval()
            def infer(h):
                v=[forecast(net,z) for z in h.split(256)]
                return [np.concatenate(t)*scale for t in zip(*v)][1:]
            estimates,cuts=calibrate(infer(x),label,infer(new),bound)
            start=0
            factor=1. if ds=="ced" else 1000.
            for r in test:
                sl=slice(start,start+len(r.y));start+=len(r.y)
                true=np.sqrt((r.y**2).mean(1));big=true>bound
                v=[]
                for est,thr in zip(estimates,cuts):
                    z=est[sl];pred=z>thr
                    v.append([factor*abs(z-true).mean(),factor*(z-true).mean(),(pred&big).sum(),
                              (pred&~big).sum(),big.sum(),big.size])
                result.append((index.index((ds,split,r.key)),s,tag,v))
            assert start==len(new)
        print("PASS",ds,split,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","source","t"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args();a.raw=a.x/"public/P11";a.na=a.x/"public/NAD"
    with ProcessPoolExecutor(a.jobs) as w:
        parts=list(w.map(one,[(a,k) for g in base.GROUPS for k in g]))
    out=np.full((430,3,len(NAMES),len(FIELDS)),np.nan);models=set()
    for rows in parts:
        for idx,s,tag,v in rows:
            j=base.SEEDS.index(s)
            assert np.isnan(out[idx,j]).all()
            out[idx,j]=v;models.add(tag)
    assert len(models)==66 and np.isfinite(out).all()
    old=np.load(RES/"p29_public.npz",allow_pickle=False)["value"]
    np.testing.assert_allclose(out[:,:,:2,0],old[:,:,:2],atol=1.e-7,rtol=2.e-6)
    path=a.t/"export/p30_public.npz"
    assert not path.exists()
    np.savez_compressed(path,metrics=out)
    store_json(path.with_suffix(".json"),dict(code=sha(Path(__file__)),sha=sha(path),methods=NAMES,
               fields=FIELDS,seeds=list(base.SEEDS),models=sorted(models),parent=sha(RES/"p29_public.json")))
    print("PASS 430 record appearances x 3 seeds x 6 methods")
