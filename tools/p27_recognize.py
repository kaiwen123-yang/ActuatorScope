"""Matched identification ablations. Train per waveform, no future labels in features."""
from pathlib import Path
import argparse,json
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from p26_train import configure
from p26_id_fit import key,LEVELS
from p19_bench import digest,store_json
from p27_excitation import WAVE,TAG,TEST

SEEDS=(5101,5102,5103)
MODES=("independent","paired","known_clock")
STEPS=768
METRICS=("delay_error_ms","filter_error","speed_log","accel_log","lag_error_ms","delay_wrong",
         "filter_wrong","speed_wrong","accel_wrong","timing_pair_wrong","limits_pair_wrong",
         "tuple_wrong","speed_high_wrong","accel_high_wrong","nll_timing","nll_limits")


def records(folder,split):
    seed=19122001 if split=="train" else TEST
    size=1024 if split=="train" else 256
    arr=[]
    for j in range(0,size,32):
        f=folder/f"{split}_{j:04d}.npz"
        note=json.loads(f.with_suffix(".json").read_text())
        assert note==dict(cfg=dict(tag=TAG,split=split,start=j),sha=digest(f))
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["key"],[[seed,i,0,k] for i in range(j,j+32) for k in range(4)])
            arr.append({k:z[k] for k in z.files if k!="key"})
    return {k:np.concatenate([x[k] for x in arr]) for k in arr[0]}


class Paired(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.layers=nn.Sequential(nn.Conv1d(8,20,7,padding=3),nn.GroupNorm(4,20),nn.SiLU(),
                nn.Conv1d(20,24,7,stride=2,padding=3),nn.GroupNorm(4,24),nn.SiLU(),
                nn.Conv1d(24,32,7,stride=2,padding=3),nn.GroupNorm(4,32),nn.SiLU(),
                nn.Conv1d(32,32,5,stride=2,padding=2),nn.GroupNorm(4,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Linear(64,21))

    def forward(self,x):
        if self.mode!="known_clock":
            x=x.clone()
            x[:,7]=0.
        h=self.layers(x)
        v=self.head(torch.cat([F.adaptive_avg_pool1d(h,3),F.adaptive_max_pool1d(h,3)],2).flatten(1))
        if self.mode=="independent":
            d,f,s,a=[l.log_softmax(1) for l in v[:,:13].split([4,3,3,3],1)]
            return d[:,:,None]+f[:,None],s[:,:,None]+a[:,None]
        return v[:,:12].log_softmax(1).reshape(-1,4,3),v[:,12:].log_softmax(1).reshape(-1,3,3)


def error(outs,theta):
    time,limit=outs
    marg=[t.exp().sum(j) for t in [time,limit] for j in (2,1)]
    theta=theta.double()
    t=key(theta)
    truth=theta.clone();truth[:,2:]=truth[:,2:].log()
    means=torch.stack([v.double()@(torch.tensor(k).double() if i<2 else torch.tensor(k).double().log())
                       for i,(v,k) in enumerate(zip(marg,LEVELS))],1)
    joint=torch.stack([time.flatten(1).argmax(1),limit.flatten(1).argmax(1)],1)
    paired=torch.stack([t[:,0]*3+t[:,1],t[:,2]*3+t[:,3]],1)
    wrong=joint!=paired
    lag=(marg[0].double()@torch.arange(1,5,dtype=torch.double)+
        marg[1].double()@(1./torch.tensor(LEVELS[1],dtype=torch.double)-1.))
    gap=(lag-theta[:,0]-(1./theta[:,1]-1.)).abs()
    miss=torch.stack([v.argmax(1)!=t[:,j] for j,v in enumerate(marg)],1)
    high=torch.stack([(marg[j][:,-1]>.5)!=(t[:,j]==2) for j in (2,3)],1)
    nll=torch.stack([-v.flatten(1)[torch.arange(len(t)),paired[:,j]] for j,v in enumerate(outs)],1)
    return torch.cat([(means-truth).abs(),gap[:,None],miss,wrong,wrong.any(1)[:,None],high,nll],1).numpy()


def fit(work,train,signal,mode,seed):
    configure(seed)
    f=work/"private"/"excite"/f"{signal}_{mode}_{seed}.pt"
    net=Paired(mode)
    x=torch.from_numpy(train["x"][:,signal])
    y=key(torch.from_numpy(train["theta"]))
    cfg=dict(code=digest(Path(__file__)),input=TAG,mode=mode,signal=signal,seed=seed,steps=STEPS)
    if f.with_suffix(".json").exists():
        m=json.loads(f.with_suffix(".json").read_text())
        assert m["cfg"]==cfg and m["sha"]==digest(f)
        net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
        return net.eval(),m
    g=torch.Generator().manual_seed(7100+seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    curve=[]
    for k in range(STEPS):
        idx=torch.randint(len(x),(64,),generator=g)
        a,b=net(x[idx])
        labels=y[idx]
        obj=F.nll_loss(a.flatten(1),labels[:,0]*3+labels[:,1])+F.nll_loss(b.flatten(1),labels[:,2]*3+labels[:,3])
        opt.zero_grad(set_to_none=True);obj.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if (k+1)%128==0:curve.append([k+1,obj.item()])
    torch.save(net.state_dict(),f)
    m=dict(cfg=cfg,sha=digest(f),params=sum(p.numel() for p in net.parameters()),loss=curve)
    store_json(f.with_suffix(".json"),m)
    print(WAVE[signal],mode,seed,curve[-1],flush=True)
    return net.eval(),m


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("--worker",type=int,choices=range(6))
    a=cli.parse_args();d=a.work
    folder=d/"private"/"excite"
    folder.mkdir(exist_ok=True)
    configure(5101)
    torch.set_num_interop_threads(1)
    tasks=[(i,m,s) for i in range(4) for m in MODES for s in SEEDS]
    if a.worker is not None:
        train=records(d/"excite","train")
        for i,m,s in tasks[a.worker::6]:fit(d,train,i,m,s)
        return
    test=records(d/"excite","dev")
    scores=[];receipt=[]
    with torch.inference_mode():
        for i,m,s in tasks:
            f=folder/f"{i}_{m}_{s}.pt"
            note=json.loads(f.with_suffix(".json").read_text())
            assert digest(f)==note["sha"] and note["cfg"]["steps"]==STEPS
            net=Paired(m)
            net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"));net.eval()
            x=torch.from_numpy(test["x"][:,i])
            outs=net(x)
            if m!="known_clock":
                q=x.clone();q[:,7]=100.
                for a0,b0 in zip(outs,net(q)):torch.testing.assert_close(a0,b0,atol=0,rtol=0)
            scores.append(error(outs,torch.from_numpy(test["theta"])))
            receipt.append(dict(signal=i,mode=m,seed=s,sha=note["sha"],params=note["params"],loss=note["loss"]))
    val=np.stack(scores).reshape(4,3,3,1024,len(METRICS))
    assert np.isfinite(val).all()
    path=d/"diagnostic"/"p27_excite.npz"
    np.savez_compressed(path,performance=val.mean(2).astype("f"),means=val.mean(3),
                       active=test["flags"].astype("f"),amp=test["amp"],travel=test["travel"])
    store_json(path.with_suffix(".json"),dict(sha=digest(path),scores=list(METRICS),models=receipt,design=TAG,
               code=digest(Path(__file__)),modes=list(MODES),seeds=list(SEEDS),training=True,hardware=False))
    print("PASS 36 terminal fits; known source age only in the privileged control")


if __name__=="__main__":
    main()
