"""Change only training sensor coverage. The evaluation uses untouched P27 views."""
from pathlib import Path
import argparse,json
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
import torch.nn.functional as F
from p27_natural import Recognizer,rec,CODE,signature,TASKS,STEPS,histories,MODES
import p27_natural_eval as audit
from p19_bench import digest,store_json
from p26_model import batch

SCRIPTS={**CODE,Path(__file__).name:digest(Path(__file__)),Path(audit.__file__).name:digest(Path(audit.__file__))}
SLOTS=np.arange(240)%20==4
RESOLUTION=np.deg2rad(.1)


def reduce(rx):
    # Requantize an already acquired simulator observation, holding the last
    # arrived sample. Never substitute measurements from a later source index.
    n=len(rx)
    valid=rx[:,:,4]==0.
    prev=np.maximum.accumulate(np.where(valid,np.arange(1,241),0),axis=1)[:,SLOTS]
    # A missing first arrival is kept missing. Never read the tail using index -1.
    ok=prev>0
    held=rx[np.arange(n)[:,None],np.maximum(0,prev-1)]
    z=np.zeros_like(rx)
    z[:,:,0]=rx[:,:,0]
    z[:,:,4]=1.
    z[:,SLOTS,4]=~ok
    z[:,SLOTS,1]=np.where(ok,np.rint(held[:,:,1]/RESOLUTION)*RESOLUTION,0.)
    z[:,SLOTS,5]=np.where(ok,held[:,:,5],0.)
    return z


def prepare(x,d):
    base=d/"private/natural"
    meta=json.loads((base/"inputs.json").read_text())
    assert meta==dict(source=signature(x),code=CODE,sha=digest(base/"train.pt"))
    v,_,_=torch.load(base/"train.pt",weights_only=True,map_location="cpu",mmap=True)
    rows=[]
    for j in range(0,1024,32):
        rx=batch(x,"train",j)["rx"]
        z=reduce(rx)
        xx,y=histories(z)
        orig,u=histories(rx)
        np.testing.assert_array_equal(y,u)
        torch.testing.assert_close(orig,v[j*8:(j+32)*8],atol=0.,rtol=0.)
        assert (xx[:,6].sum(1)>=11).all() and (xx[:,6].sum(1)<=12).all()
        alt=rx.copy();alt[:,105:,1:]+=1.
        np.testing.assert_array_equal(z[:,:105],reduce(alt)[:,:105])
        rows.append(xx)
    folder=d/"private/mixed"
    folder.mkdir(exist_ok=False)
    torch.save(torch.cat(rows),folder/"sparse.pt")
    store_json(folder/"inputs.json",dict(original=digest(base/"inputs.json"),sha=digest(folder/"sparse.pt"),
                                         code=SCRIPTS))
    print("PASS training-only reduction, counts by arrivals",torch.bincount(torch.cat(rows)[:,6].sum(1).long()).tolist())


def fit(x,d,idx):
    name,s=TASKS[idx]
    rec.configure(s)
    base=d/"private/natural";folder=d/"private/mixed"
    meta=json.loads((base/"inputs.json").read_text())
    assert meta==dict(source=signature(x),code=CODE,sha=digest(base/"train.pt"))
    assert json.loads((folder/"inputs.json").read_text())==dict(original=digest(base/"inputs.json"),
                sha=digest(folder/"sparse.pt"),code=SCRIPTS)
    file=folder/f"{name}_{s}.pt"
    assert not file.exists()
    a,t,y=torch.load(base/"train.pt",weights_only=True,map_location="cpu",mmap=True)
    b=torch.load(folder/"sparse.pt",weights_only=True,map_location="cpu",mmap=True)
    net=Recognizer(name)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    gen=torch.Generator().manual_seed(7100+s)
    pick=torch.Generator().manual_seed(17710+s)
    trace=[];count=0
    for step in range(STEPS):
        ix=torch.randint(len(a),(64,),generator=gen)
        sparse=torch.rand((64,),generator=pick)<.5
        count+=int(sparse.sum())
        view=torch.where(sparse[:,None,None],b[ix],a[ix])
        out=net(view,t[ix//4])
        loss=F.nll_loss(out.flatten(1),y[ix])
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        if (step+1)%128==0:
            trace.append([step+1,loss.item()])
            print(name,s,trace[-1],flush=True)
    torch.save(net.state_dict(),file)
    store_json(file.with_suffix(".json"),dict(mode=name,seed=s,trace=trace,coarse=count,
                    inputs=digest(folder/"inputs.json"),sha=digest(file),code=SCRIPTS))


def init(x,d):
    folder=d/"private/mixed"
    nets=[];receipts=[]
    for s in audit.SEEDS:
        part={k:audit.load(x,d,s,k)[0] for k in ("vote","joint")}
        for k in MODES:
            f=folder/f"{k}_{s}.pt"
            r=json.loads(f.with_suffix(".json").read_text())
            assert (r["mode"],r["seed"],r["code"],r["sha"])==(k,s,SCRIPTS,digest(f))
            assert r["trace"][-1][0]==STEPS and r["inputs"]==digest(folder/"inputs.json")
            net=Recognizer(k)
            net.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            part[k]=net.eval()
            receipts.append(r)
        nets.append(part)
    return nets,receipts


def one(task):
    with patch.object(audit,"init",init):
        return audit.one(task)


def score(x,d,jobs):
    source=audit.RES/"p27_natural.json"
    info=json.loads(source.read_text())
    assert info["methods"]==audit.NAMES and info["classifiers"]==audit.CLASSIFIERS
    tasks=[(x,d,k,v,j) for k in audit.ROOTS for v in audit.VIEWS for j in (0,128)]
    with ProcessPoolExecutor(jobs) as pool:
        r=list(pool.map(one,tasks))
    assert all(z[1]==r[0][1] for z in r)
    arrays={}
    for idx,k in enumerate(("identity","metrics","picks")):
        v=np.stack([np.concatenate([r[j][0][idx],r[j+1][0][idx]],2) for j in range(0,8,2)])
        arrays[k]=v.astype("u1" if k=="picks" else "f")
    file=d/"diagnostic/p27_mixed.npz"
    assert not file.exists()
    np.savez_compressed(file,**arrays)
    store_json(file.with_suffix(".json"),dict(sha=digest(file),code=SCRIPTS,original=digest(source),
                                              fits=r[0][1],hardware=False))
    print("PASS same frozen action predictors and test views")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("x",type=Path);p.add_argument("d",type=Path)
    p.add_argument("--prepare",action="store_true");p.add_argument("--worker",type=int,choices=range(9))
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    rec.configure(5101)
    if a.prepare:prepare(a.x,a.d)
    elif a.worker is not None:fit(a.x,a.d,a.worker)
    else:score(a.x,a.d,a.jobs)
