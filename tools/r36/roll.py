"""Reconstruct 240 frozen H pilots. Replay submitted reference increments, no feedback after cut."""
from common import *
import pilot
import torch as th
import sys
from itertools import product

T=16
def select():
    groups=[];basis=DATA/"h/dev108/validation"
    for j,f in enumerate(sorted(basis.glob("*/command.npz"))):
        with np.load(f,allow_pickle=False) as a:
            _,_,_,ix=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                    a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)
            cuts=[];n=0
            while n+T<=len(ix):
                if ix[n+T-1]-ix[n]==T-1:
                    cuts.append(n);n+=T
                else:n+=1
            check(len(cuts)>0,"H16 coverage")
            ids=np.array(cuts)[:,None]+np.arange(T)
            check(np.all(np.diff(ix[ids],axis=1)==1),"broken H16")
            groups.append((len(ix),ids))
    check(len(groups)==12,"validation fold")
    return np.vstack([g[1]+sum(a[0] for a in groups[:j]) for j,g in enumerate(groups)])

def advance(x,u,out):
    # out = next q - current command, next I - previous I
    dq=out[...,0]+u[...,0]
    last_i=out[...,1]+u[...,2]
    z=x[:,:,1:].clone()
    z[...,5]-=dq.unsqueeze(-1)
    z[:,:,0,0]=0;z[:,:,0,2]=0;z[:,:,0,4]=0;z[:,:,0,6]=0
    row=th.stack([dq,-out[...,0],u[...,1],last_i,out[...,1],th.zeros_like(dq),u[...,3]],-1)
    return th.cat([z,row[:,:,None]],2)

@th.inference_mode()
def run(variant,seed):
    verify();pilot.seed_all(seed);th.set_num_threads(1)
    th.cuda.set_per_process_memory_fraction(.22)
    test=pilot.sample("H_validation")
    train=pilot.sample("H_train")
    idx=th.tensor(select(),device="cuda")
    check((test[3][idx]==test[3][idx[:,:1]]).all().item(),"record boundary")
    x0=test[0][idx[:,0]]
    cmd=test[1][idx[:,:,None],th.arange(6,device="cuda"),1]
    current=test[1][idx][...,2]+test[2][idx][...,1]
    truth=test[2][idx][...,0]
    rec=test[3][idx[:,0]]
    save(DATA/"roll_index.npz",index=idx.cpu().numpy(),record=rec.cpu().numpy()) if variant=="plain" and seed==3601 else None
    for n,arm in product(pilot.BUDGETS,pilot.BASE):
        f=RUN/"models"/f"H_{variant}_{seed}_{arm}_{n}.pt"
        data=th.load(f,weights_only=True,map_location='cpu')
        sig=data["sig"]
        check(sig["code"]==sha(Path(pilot.__file__)) and sig["seed"]==seed and sig["arm"]==arm and sig["n"]==n and sig["variant"]==variant,"model identity")
        check(sig["target"]==[sha(DATA/(name+".npz")) for name in ("H_train","H_validation","families_train")],"target receipt")
        chosen=th.tensor(sig["ids"],device="cuda")
        ix=th.nonzero(th.isin(train[3],chosen)).flatten()
        sx,su,sy=pilot.scales(train,ix)
        net=pilot.Shared(variant).cuda();head=pilot.Head(6).cuda()
        if data["net"]:net.load_state_dict(data["net"])
        else:
            pilot.seed_all(seed)
            net=pilot.Shared(variant).cuda()
            if arm!="T1-F":
                src=th.load(RUN/"models"/f"{variant}_{seed}_{pilot.BASE[arm]}.pt",weights_only=True,map_location="cpu")
                check(src["sig"]["sources"]==sig["sources"],"frozen trunk")
                net.load_state_dict(src["state"])
        head.load_state_dict(data["head"]);net.eval();head.eval()
        # Verify reconstruction on the original one-step metric.
        v,_,r=pilot.panel("H_validation",[sx,su,sy],test)
        np.testing.assert_allclose(pilot.score(net,head,v,[sx,su,sy],r),data["scores"],rtol=3e-5,atol=3e-7)
        x=x0;qs=[];amps=[]
        for j in range(T):
            delta=cmd[:,j]
            # The only future input is the recorded reference change (retrospective conditioning).
            u=th.stack([delta+x[:,:,-1,1],delta,x[:,:,-1,3],th.full_like(delta,.05)],-1)
            pred=head(net((x/sx[:,None]).clamp(-12,12),(u/su).clamp(-12,12),pilot.odds(x)[0]))*sy
            qs.append(pred[...,0]);amps.append(pred[...,1]+u[...,2])
            x=advance(x,u,pred)
        qerr=(th.stack(qs,1)-truth).abs()*1000
        ipred=th.stack(amps,1)
        errors=[]
        for h in (1,4,8,16):
            ref=current[:,:h];estimate=ipred[:,:h]
            peak=ref.abs().amax((1,2))-estimate.abs().amax((1,2))
            vals=th.stack([qerr[:,:h].mean((1,2)),(ref-estimate).abs().mean((1,2)),
                           peak.abs(),peak.clamp_min(0)],1)
            errors.append(th.stack([vals[rec==k].mean(0) for k in range(12)]))
        arr=th.stack(errors)
        check(th.isfinite(arr).all().item(),"unstable replay")
        save(DATA/f"roll_{variant}_{seed}_{arm}_{n}.npz",errors=arr.cpu().numpy(),model=np.array(sha(f)),code=np.array(sha(Path(__file__))))
        print(variant,seed,arm,n,len(idx),arr[-1].mean(0).tolist(),flush=True)

def aggregate():
    verify();ds=np.load(DATA/"roll_index.npz")
    results={}
    for n in pilot.BUDGETS:
        m={}
        for variant,arm in product(("plain","signed"),pilot.BASE):
            a=[]
            for s in SEEDS:
                f=DATA/f"roll_{variant}_{s}_{arm}_{n}.npz"
                data=np.load(f)
                check(data["code"].item()==sha(Path(__file__)) and data['model'].item()==sha(RUN/"models"/f"H_{variant}_{s}_{arm}_{n}.pt"),"checkpoint")
                a.append(data["errors"].astype(float))
            m[variant+"_"+arm]=np.stack(a)
        res={}
        for v in ("plain","signed"):
            d=m[v+"_T5"]-m[v+"_T6"]
            boot=np.random.default_rng(361601).integers(0,12,(10000,12))
            ci=np.quantile(d.mean(0)[:,boot,:].mean(2),[.025,.975],axis=1)
            res[v]=dict(gain=d.mean((0,2)).tolist(),bounds=ci.tolist(),win_files=(d.mean(0)>0).sum(1).tolist())
        results[str(12*n)]=dict(means={k:v.mean((0,2)).tolist() for k,v in m.items()},comparisons=res)
    report("roll",windows=int(len(ds["index"])),records=12,models=240,horizon=[1,4,8,16],columns=["q_mrad","current_A","peak_mae_A","peak_under_A"],groups=results)

if __name__=="__main__":
    if sys.argv[1]=="score":aggregate()
    else: run(sys.argv[1],int(sys.argv[2]))
