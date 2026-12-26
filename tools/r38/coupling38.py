"""Cross-joint incremental information in recorded PiPER-H commands. No new acquisition."""
from collections import Counter
from pathlib import Path
import csv
import sys
import math
import numpy as np
import torch as t
from torch import nn
from core38 import D,DOC,SEEDS,read,write,sha,save,load,signed
from records38 import STORE,DATA,arm,export_csv
from latent_train38 import save_torch

PLACE=STORE/"coupling"
PLACE.mkdir(exist_ok=True)
MODES=("local","history","commands","complete")
EPOCHS=20
BATCH=2048
HIDDEN=64
WIDTH=88


def signals(part):
    folder=DATA/"h/dev108"
    x=load(DATA/("H_"+part+".npz"))
    marks={r["id"]:r for r in csv.DictReader((DATA/"h/metrics.tsv").open(),delimiter="\t")}
    task=np.array([marks[p.parent.name]["family"] for p in sorted((folder/part).glob("*/command.npz"))])
    assert len(task)==(96 if part=="train" else 12) and len(set(task))==12
    assert all(v==(8 if part=="train" else 1) for v in Counter(task).values())
    features=np.concatenate((x["x"].reshape(len(x["x"]),6,84),x["u"]),axis=-1)
    assert features.shape==(len(x["x"]),6,WIDTH)
    return features.reshape(len(features),-1).astype("d"),x["y"].astype("d"),x["rec"],task


def masks():
    mat=np.zeros((4,6,6,WIDTH),"f")
    for j in range(6):
        mat[:,j,j]=1
    mat[[1,3],:,:,:84]=1
    mat[[2,3],:,:,85]=1
    mask=mat.reshape(24,-1)
    np.testing.assert_array_equal(mask.sum(1),np.repeat([88,508,93,513],6))
    return mask


def standardize(a,b):
    center=a.mean(0)
    unit=a.std(0).clip(1.e-6)
    scale=lambda x:np.clip((x-center)/unit,-12.,12.)
    return scale(a),scale(b),center,unit


def linear(x,y,z):
    H=x.T@x/len(x)
    rhs=x.T@y.reshape(len(x),12)/len(x)
    outputs=[]
    for j,row in enumerate(masks()):
        take=np.flatnonzero(row)
        mat=H[np.ix_(take,take)]+.01*np.eye(len(take))
        begin=(j%6)*2
        w=np.linalg.solve(mat,rhs[take,begin:begin+2])
        outputs.append(z[:,take]@w)
    return np.stack(outputs,1).reshape(len(z),4,6,2)


class Joint(nn.Module):
    """24 masked readouts share the batch, but no inputs, weights or hidden activations."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mask",t.tensor(masks()))
        self.w1=nn.Parameter(t.randn(6*4,6*WIDTH,HIDDEN))
        self.b1=nn.Parameter(t.zeros(24,1,HIDDEN))
        self.w2=nn.Parameter(t.randn(24,HIDDEN,HIDDEN)*math.sqrt(2./HIDDEN))
        self.b2=nn.Parameter(t.zeros(24,1,HIDDEN))
        self.w3=nn.Parameter(t.randn(24,HIDDEN,2)*.012)
        self.b3=nn.Parameter(t.zeros(24,1,2))
        with t.no_grad():
            for p in (self.w1,self.w2,self.w3):
                p.copy_(p[:6].repeat(4,1,1))
            self.w1.mul_(math.sqrt(2./WIDTH))
        self.register_buffer("norm",(WIDTH/self.mask.sum(1)).sqrt())
    def forward(self,x):
        w=(self.w1*self.mask[:,:,None]*self.norm[:,None,None]).transpose(0,1).reshape(6*WIDTH,-1)
        u=(x@w).reshape(len(x),24,HIDDEN).transpose(0,1)
        h=t.nn.functional.silu(u+self.b1)
        h=t.nn.functional.silu(t.bmm(h,self.w2)+self.b2)
        return (t.bmm(h,self.w3)+self.b3).transpose(0,1).reshape(len(x),4,6,2)


def fit(x,y,z,seed):
    t.manual_seed(seed)
    rng=np.random.default_rng([seed,3803601])
    net=Joint().cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02,fused=True)
    a,b,c=[t.tensor(d,dtype=t.float32,device="cuda") for d in (x,y,z)]
    curve=[]
    for epoch in range(EPOCHS):
        opt.param_groups[0]["lr"]=.00025+.001125*(1+math.cos(np.pi*epoch/EPOCHS))
        order=t.from_numpy(rng.permutation(len(x))).cuda()
        values=[]
        for idx in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            out=net(a.index_select(0,idx))
            delta=out-b.index_select(0,idx)[:,None]
            losses=delta.square().mean((0,2,3))
            losses.sum().backward()
            opt.step()
            values.append(losses.detach())
        stats=t.stack(values)
        assert t.isfinite(stats).all()
        curve.append(stats.mean(0).tolist())
    net.eval()
    with t.no_grad():
        pred=net(c)
        for j in range(6):
            # Causal/permission guard: other axes cannot affect the excluded inputs.
            perturbed=c[:16].clone()
            perturbed[:,net.mask[j]==0]*=-5.
            t.testing.assert_close(net(perturbed)[:,0,j],net(c[:16])[:,0,j],atol=1.e-6,rtol=0.)
        assert pred.isfinite().all()
    return pred.cpu().numpy().astype("d"),net.state_dict(),curve


def signature():
    return dict(code=signed(__file__),inputs=[sha(DATA/f"H_{s}.npz")for s in ("train","validation")],
              source=sha(DATA/"h/dev108/SHA256SUMS"),split=sha(DATA/"h/metrics.tsv"))


def run():
    t.backends.cuda.matmul.allow_tf32=False
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(.041)
    source=signature()
    arm()
    a,y,record,task=signals("train")
    b,_,pick,families=signals("validation")
    assert sorted(families)==sorted(set(task))
    files={}
    for j,family in enumerate(["all",*families]):
        use=task[record]!=family
        query=(families[pick]==family) if family!="all" else np.ones(len(pick),bool)
        assert len(np.unique(record[use]))==(96 if family=="all" else 88)
        assert set(task[record[use]])==set(task)-{family}
        x,z,center,unit=standardize(a[use],b[query])
        offset=y[use].mean(0)
        scale=y[use].std(0).clip(1.e-6)
        target=(y[use]-offset)/scale
        # The validation targets are not used to normalize features or choose the fit.
        predictions={"ridge":linear(x,target,z)*scale+offset}
        for seed in SEEDS:
            f=PLACE/f"model_{j:02d}_{seed}.pt"
            trace=f.with_suffix(".json")
            if trace.exists():
                m=read(trace)
                assert m["version"]==source and m["weight"]==sha(f)
                q=f.with_suffix(".npz")
                assert sha(q)==m["prediction"]
                predictions[str(seed)]=load(q)["prediction"]
                continue
            r,w,curve=fit(x,target,z,seed)
            predictions[str(seed)]=r*scale+offset
            save_torch(f,dict(weights=w,mean=t.from_numpy(center),units=t.from_numpy(unit),
                                offset=t.from_numpy(offset),scale=t.from_numpy(scale)))
            q=f.with_suffix(".npz")
            save(q,prediction=predictions[str(seed)])
            write(trace,dict(version=source,weight=sha(f),prediction=sha(q),family=str(family),seed=seed,
                train_records=int(len(np.unique(record[use]))),train_windows=len(x),valid_windows=len(z),
                curve=curve,steps=EPOCHS*math.ceil(len(x)/BATCH)))
        out=PLACE/f"fold_{j:02}.npz"
        save(out,index=np.flatnonzero(query),**predictions)
        files[out.name]=sha(out)
        print("locked",j,family,len(x),len(z),flush=True)
    write(PLACE/"locked.json",dict(source=source,files=files))


def summarize():
    meta=read(PLACE/"locked.json")
    assert meta["source"]==signature() and len(meta["files"])==13
    b,gold,pick,families=signals("validation")
    rows=[]
    fits=[]
    for j,(key,digest) in enumerate(sorted(meta["files"].items())):
        path=PLACE/key
        assert digest==sha(path)
        data=load(path)
        take=data.pop("index")
        assert len(np.unique(pick[take]))==(12 if j==0 else 1)
        if j:
            assert np.all(families[pick[take]]==families[j-1])
        for seed in SEEDS:
            m=read(PLACE/f"model_{j:02d}_{seed}.json")
            assert sha(PLACE/f"model_{j:02d}_{seed}.pt")==m["weight"]
            fits.append({k:m[k]for k in ("family","seed","train_records","train_windows","valid_windows","steps","weight","prediction")})
        for r in np.unique(pick[take]):
            mask=pick[take]==r
            for model,keys in [("linear",["ridge"]),("mlp",list(map(str,SEEDS)))]:
                errors=[np.sqrt(np.square(data[k][mask]-gold[take][mask,None]).mean(0)) for k in keys]
                err=np.mean(errors,0)
                for index,mode in enumerate(MODES):
                    for axis in range(6):
                        rows.append(dict(split="omit_family" if j else "all",family=families[r],model=model,
                            scope=mode,axis=axis+1,seeds=len(keys),windows=int(mask.sum()),
                            angle_mrad=1000.*err[index,axis,0],current_A=err[index,axis,1]))
    assert len(rows)==1152 and len(fits)==39
    export_csv("coupling.csv",rows)
    export_csv("coupling_models.csv",fits)
    print("scored",len(rows),len(fits),sum(r["steps"] for r in fits))


if __name__=="__main__":
    run()
    summarize()
