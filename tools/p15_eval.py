"""Uncensored, no-deadline 49-way evaluation and checkpoint manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from p15_data import WORK,ROOT,OUT,read,config,fam,locked,record,now
from p15_train import MODELS,BASE,ABLATIONS,SIZES,SEEDS,prepare,WorldFork,signature
from fork.p15_world import onehot,classes

EXTRA=WORK/"extended"
PHYS=("gn4","signed","first","seven")
FIELDS=("position","effect","cost","regret","centered","early","mid","late",
        "cut_load","cut_velocity","cut_integral","cut_heat","state","param","inertia",
        "delay","servo","aw","motor","current","shaft_speed","energy","spread","entropy",
        "inside","coverage","pmax","world_error","all_miss","agree_miss")
BATCH=64


def models():
    spec={}
    for folder,prefix,sizes in ((MODELS,"base",SIZES),(EXTRA,"long",("1440k","14400k"))):
        for size in sizes:
            kinds=BASE+ABLATIONS if size=="1440k" and prefix=="base" else BASE
            for kind in kinds:
                for seed in SEEDS:
                    spec[f"{prefix}_{size}_{kind}_{seed}"]=folder/f"{size}_{kind}_{seed}"
    assert len(spec)==87
    return spec


def restore(folder,device="cuda"):
    info=json.loads((folder/"train.done").read_text())
    cfg=info["config"]
    assert info["exit"]==0 and cfg["steps"]==(2048 if folder.parent==EXTRA else 1024)
    path=folder/"last.pt"
    assert fam.digest(path)==info["checkpoint"]
    data=torch.load(path,map_location="cpu",weights_only=True)
    assert data["config"]==cfg and data["step"]==cfg["steps"]
    assert {int(a["step"]) for a in data["optimizer"]["state"].values()}=={cfg["steps"]}
    model=WorldFork(cfg["size"],cfg["kind"])
    assert sum(p.numel() for p in model.parameters())==info["parameters"]
    model.load_state_dict(data["net"])
    model.to(device).eval()
    return model,info


def receipt():
    sig=signature()
    records={}
    schedules={}
    for key,path in models().items():
        info=json.loads((path/"train.done").read_text())
        cfg=info["config"]
        assert info["exit"]==0 and fam.digest(path/"last.pt")==info["checkpoint"]
        if path.parent==MODELS:
            assert cfg["source"]==sig
        else:
            before=records[key.replace("long_","base_")]
            assert info["trace"][:8]==before["trace"]
            assert json.loads((path/"origin.json").read_text())["sha"]==before["checkpoint"]
        schedule=(cfg["seed"],cfg["steps"])
        assert schedules.setdefault(schedule,cfg["sampling"])==cfg["sampling"]
        assert len(info["trace"])==cfg["steps"]//128
        assert abs(info["parameters"]/(int(cfg["size"][:-1])*1000)-1.)<.05
        records[key]=info
    deps=[Path(__file__),ROOT/"tools/p15_score.py",ROOT/"tools/p15_extend.py",
          ROOT/"tools/p15_data.py",ROOT/"tools/p15_train.py",ROOT/"tools/fork/p15_world.py"]
    return dict(source={p.name:fam.digest(p) for p in deps},training=sig,models=records,
                roots={k:config(k)["root"] for k in ("train","dev","repeat","shift")},
                hardware=False,selection="terminal step, independent decisions",fields=FIELDS)


def freeze():
    cfg=receipt()
    dest=WORK/"evaluation.lock"
    if dest.exists():
        assert json.loads(dest.read_text())==json.loads(json.dumps(cfg))
    else:
        record(dest,cfg)
    record(OUT/"p15_model_receipt.json",cfg)
    assert fam.digest(dest)==fam.digest(OUT/"p15_model_receipt.json")
    print("LOCK",fam.digest(dest),len(cfg["models"]),flush=True)


def rms(x):
    return x.square().mean(-1).sqrt()


def materialize(panel):
    blocks=[]
    for d in read(panel):
        x,y=prepare(d)
        x={k:v.float() if v.dtype==torch.float16 else v for k,v in x.items()}
        phys=torch.as_tensor(d["physical"].astype("i8"),device="cuda")
        world_cls=onehot(classes(torch.as_tensor(d["params"],device="cuda")))
        actual=rms(y["y"].double()-y["ref"][:,None].double())
        blocks.append((x,y,phys,world_cls,actual))
    return blocks


def evaluate(net,block):
    x,y,phys,distribution,actual=block
    chosen=None
    if isinstance(net,str):
        w=x["prior"]
        trajectory=x["base"]
        states=x["init"]
        dyn=x["ev"][...,[0,1,2,4,7]]*w.new_tensor([.25,1.,1.,1.,1.])
        if net=="signed":
            trajectory=trajectory+x["signed"].repeat_interleave(10,-1)
            chosen=phys[:,1]
        elif net=="first":
            w=torch.zeros_like(w)
            w[:,0]=1.
            chosen=phys[:,2]
        elif net=="gn4":
            chosen=phys[:,0]
    else:
        trajectory,dyn,states,cats,w=net(x)
        distribution=torch.cat([v.softmax(-1) for v in cats.split((4,3,4),-1)],-1)
    truth=y["y"]
    ref=y["ref"]
    mean=(trajectory*w[:,:,None,None]).sum(1)
    error=mean-truth
    world_cost=rms(trajectory.double()-ref[:,None,None].double())
    price=(world_cost*w[:,:,None].double()).sum(1)
    if chosen is None:
        chosen=price[:,::8].argmin(1)*8 if isinstance(net,str) and net=="seven" else price.argmin(1)
    # Retain the native FP64 GN4 original tie choice. The evaluation cost is
    # recomputed from common FP32 target arrays with an FP64 RMS reduction.
    j=torch.arange(len(actual),device=w.device)
    val=actual[j,chosen]
    reg=val-actual.amin(1)
    centered=price-actual
    state=((states*w[...,None]).sum(1)-y["state"]).abs()
    probs=(distribution*w[...,None]).sum(1)
    hit=[(q.argmax(-1)==y["category"][:,i]).float() for i,q in enumerate(probs.split((4,3,4),-1))]
    future=((dyn*w[:,:,None,None,None]).sum(1)-y["future"]).abs().mean((1,2))
    # Energy score on full trajectories using RMS distance. Each candidate
    # evaluates a 4-component mixture, with no Gaussian assumption.
    distance=rms(trajectory-truth[:,None]).mean(-1)
    expected=(distance*w).sum(1)
    div=torch.zeros_like(expected)
    for m in range(4):
        for l in range(m):
            div=div+w[:,m]*w[:,l]*rms(trajectory[:,m]-trajectory[:,l]).mean(-1)
    active=w>0
    lo=trajectory.masked_fill(~active[:,:,None,None],torch.inf).amin(1)
    hi=trajectory.masked_fill(~active[:,:,None,None],-torch.inf).amax(1)
    inside=((truth>=lo)&(truth<=hi)).float().mean((1,2))
    votes=world_cost.argmin(2)
    vote_cost=actual.gather(1,votes)
    no_hit=((vote_cost>actual.amin(1,keepdim=True)+1.e-8)|~active).all(1)
    same=((votes==votes[:,:1])|~active).all(1)
    measures=(rms(error).mean(1),rms(error[:,1:]-error[:,:1]).mean(1),val,reg,
             rms(centered-centered.mean(1,keepdim=True)),rms(error[:,:,:17]).mean(1),
             rms(error[:,:,:100]).mean(1),rms(error[:,:,100:]).mean(1),state[:,2]*400,state[:,3]*6,
             state[:,5],state[:,8]*.03,state[:,:11].mean(1),state[:,11:].mean(1),state[:,15]*.006,
             *hit,future[:,0]*400,future[:,1]*4,future[:,4]*8,expected-div,div,
             -(w*w.clamp_min(1.e-12).log()).sum(1),inside,
             (price.gather(1,actual.argmin(1,keepdim=True))[:,0]-price.amin(1)<=.1).float(),
             w.max(1).values,expected,no_hit.float(),(no_hit&same).float())
    assert len(measures)==len(FIELDS)
    return torch.stack(measures,-1),chosen,price


@torch.inference_mode()
def run(panel,wait):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    lock=None
    if panel!="dev":
        path=WORK/"evaluation.lock"
        lock=json.loads(path.read_text())
        assert lock["source"][Path(__file__).name]==fam.digest(Path(__file__))
    folder=WORK/"scores"/panel
    with locked(folder):
        blocks=materialize(panel)
        todo={**{k:None for k in PHYS},**models()}
        while todo:
            ready=[k for k,p in todo.items() if p is None or (p/"train.done").exists()]
            if not ready:
                if not wait:
                    break
                record(folder/"waiting.json",dict(pending=list(todo),updated=now()))
                time.sleep(5)
                continue
            key=ready[0]
            p=todo.pop(key)
            checksum="physical" if p is None else json.loads((p/"train.done").read_text())["checkpoint"]
            if lock and p:
                assert checksum==lock["models"][key]["checkpoint"]
            dest=folder/f"{key}.npz"
            done=dest.with_suffix(".done")
            tag=dict(name=key,panel=panel,checkpoint=checksum,code=fam.digest(Path(__file__)),exit=0)
            if done.exists():
                assert json.loads(done.read_text())==dict(tag,output=fam.digest(dest))
                continue
            record(folder/"heartbeat.json",dict(key=key,updated=now()))
            net=key if p is None else restore(p)[0]
            results=[evaluate(net,b) for b in blocks]
            values,pick,price=[torch.cat(parts).cpu().numpy() for parts in zip(*results)]
            assert values.shape==(config(panel)["parents"]*8,len(FIELDS)) and np.isfinite(values).all()
            assert pick.max()<49 and np.isfinite(price).all()
            extra={}
            if key=="gn4":
                extra["actual"]=torch.cat([b[-1] for b in blocks]).cpu().numpy()
            np.savez(dest,values=values,pick=pick.astype("u1"),price=price,**extra)
            record(done,dict(tag,output=fam.digest(dest)))
            print(panel,key,"pos effect track regret",np.round(values[:,:4].mean(0),5),flush=True)
            del net,results
        if not todo:
            record(folder/"complete.json",dict(panel=panel,n=len(PHYS)+len(models()),exit=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("panel",choices=("dev","repeat","shift","freeze"))
    cli.add_argument("--wait",action="store_true")
    a=cli.parse_args()
    if a.panel=="freeze":
        freeze()
    else:
        run(a.panel,a.wait)
