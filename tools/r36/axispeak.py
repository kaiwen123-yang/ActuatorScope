"""Decompose H replay using per-axis peak MAE, leave-J3-out maximum and simple causal baselines."""
from common import *
import pilot,roll,longrun as lr
from evidence import CI
import torch as th
import sys
from itertools import product
ROOT=RUN/"dr/d8";ROOT.mkdir(exist_ok=True)
def measure(pred,y,rec):
    pk=y[...,1].abs().amax(1);hat=pred[...,1].abs().amax(1)
    keep=[0,1,3,4,5]
    absolute=(pk-hat).abs()
    diff=(y[...,1]-pred[...,1]).abs().mean(1)
    data=th.cat([absolute,diff,absolute.mean(1,keepdim=True),
        (pk[:,keep].amax(1)-hat[:,keep].amax(1)).abs()[:,None],
        (pk.amax(1)-hat.amax(1)).abs()[:,None]],dim=1)*1000
    return th.stack([data[rec==j].mean(0) for j in range(12)]).cpu().numpy().astype(float)

@th.inference_mode()
def run(s):
    verify();th.set_num_threads(1);th.cuda.set_per_process_memory_fraction(.14);pilot.seed_all(s)
    test=pilot.sample("H_validation");train=pilot.sample("H_train")
    ix=th.tensor(roll.select(),device="cuda");rec=test[-1][ix[:,0]]
    x,cmd,y=lr.label(test,ix)
    for n in (1,2,4,8):
        data={}
        for variant,arm in product(["plain","signed"],["T5","T6","Ktime","T5-X"]):
            f=lr.name(variant,s,arm,n)
            check(sha(f)==json.loads((lr.DEST/f"manifest_{n}.json").read_text())[f.stem],"receipts")
            b=th.load(f,map_location="cpu",weights_only=True)
            net=pilot.Shared(variant).cuda();head=pilot.Head(6).cuda()
            st,_=lr.source(variant,s,arm,False)
            net.load_state_dict(st);head.load_state_dict(b["head"])
            net.eval();head.eval()
            ids=th.tensor(b["sig"]["records"],device="cuda")
            select=th.nonzero(th.isin(train[3],ids)).flatten()
            scale=pilot.scales(train,select)
            z=lr.unroll(net,head,x,cmd,scale)
            d=measure(z,y,rec)
            np.testing.assert_allclose(d[:,-1],np.array(b["values"])[3,:,2]*1000,rtol=4e-5,atol=4e-5)
            data[variant+"_"+arm]=d
        # Ridge predicts absolute current maxima from the same cut and the recorded command path.
        # No label is used when building validation features.
        def raw(batch,id):
            z,u,targ=lr.label(batch,id)
            return th.cat([z.flatten(1),u.flatten(1)],1).double(),targ[...,1].abs().amax(1).double()
        # All 16 windows must be contiguous in the raw trajectory. Check all 15 consecutive transitions.
        ids16=[]
        for file in sorted((DATA/"h/dev108/train").glob("*/command.npz")):
            with np.load(file) as a:
                _,_,_,steps=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)
            ids16.append(np.r_[np.diff(steps),9])
        z=np.concatenate(ids16)
        ok=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(z,15).max(1)==1)
        starts=th.tensor(ok,device="cuda")
        starts=starts[th.isin(train[3][starts],ids)]
        trainix=starts[:,None]+th.arange(16,device="cuda")
        check((train[3][trainix]==train[3][starts,None]).all().item(),"H16 train")
        F,V=raw(train,trainix);G,_=raw(test,ix)
        mean=F.mean(0);scale=F.std(0).clamp_min(1e-6)
        F=(F-mean)/scale;G=(G-mean)/scale;mu=V.mean(0)
        beta=th.linalg.solve(F.T@F+.01*len(F)*th.eye(F.shape[1],device="cuda",dtype=F.dtype),F.T@(V-mu))
        pred=(G@beta+mu).clamp_min(0).float()
        left=th.zeros_like(y)
        left[:,:,:,1]=pred[:,None,:]
        # Its mean trajectory error has no interpretation; only peak fields are used.
        data["peak_ridge"]=measure(left,y,rec)
        left[:,:,:,1]=x[:,:,-1,3][:,None,:];data["hold"]=measure(left,y,rec)
        save(ROOT/f"{n}_{s}.npz",**data,code=np.array(sha(Path(__file__))))
        print("OK",s,n,len(trainix),flush=True)
def score():
    verify()
    results={}
    for n in (1,2,4,8):
        files=[np.load(ROOT/f"{n}_{s}.npz") for s in SEEDS]
        check(all(f["code"].item()==sha(Path(__file__)) for f in files),"signature")
        z={k:np.stack([f[k] for f in files])[:,:,[0,1,2,3,4,5,12,13,14]] for k in files[0].files if k!="code"}
        check(all(v.shape==(3,12,9) and np.isfinite(v).all() for v in z.values()),"matrix")
        out={}
        for k in ("signed","plain"):
            for baseline in (k+"_T5",k+"_Ktime","peak_ridge","hold"):
                out[baseline+"_minus_"+k+"_T6"]=CI(z[baseline]-z[k+"_T6"])
        results[str(12*n)]=dict(means={k:v.mean((0,1)).tolist() for k,v in z.items()},pairs=out)
    report("d8",results=results,files=12,units="mA",labels=["J1","J2","J3","J4","J5","J6","axis_mean","max_excluding_J3","max_all"])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
