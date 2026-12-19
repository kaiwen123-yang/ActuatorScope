"""Fixed exposure depth comparison on a second pair of unused development roots."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import p15_data as d

FOLDER=d.WORK/"depth"
SPLITS={"repeat":(15121906,256),"shift":(15121907,128)}
SIZES=("1440k","14400k")
KINDS=("fork","plain","gru")
PHYS=("gn4","signed","first","seven")
SEEDS=(5101,5102,5103)
EXPOSURE=("two","four","eight","base","coupled","prior","noroute")
OUT=d.OUT


def heads():
    for e in EXPOSURE:
        for size in SIZES:
            for k in (("fork",) if e in ("prior","noroute") else KINDS):
                for seed in SEEDS:
                    yield e,size,k,seed


def names():
    return list(PHYS)+[f"{e}_{size}_{k}_{s}" for e,size,k,s in heads()]


def file(e,key):
    if e=="base":
        return d.WORK/"weights"/key/"last.pt"
    if e in ("coupled","prior","noroute"):
        return d.WORK/"coupled"/key/"last.pt"
    if e=="two":
        return d.WORK/"more_models"/key/"last.pt"
    return FOLDER/"models"/key/("four.pt" if e=="four" else "last.pt")


def signature():
    files=[Path(__file__),d.ROOT/"tools/p15_depth.py",d.ROOT/"tools/p15_exposure_score.py",
           d.ROOT/"tools/p15_data.py",d.ROOT/"tools/p15_eval.py",d.ROOT/"tools/fork/p15_world.py"]
    files.extend([d.ROOT/"tools/fork/p15_coupled.py",d.ROOT/"tools/p15_coupled_train.py"])
    return {p.name:d.fam.digest(p) for p in files}


def freeze():
    prior=json.loads((OUT/"p15_model_receipt.json").read_text())
    models={}
    coupled={}
    for size in SIZES:
        for k in KINDS:
            for s in SEEDS:
                key=f"{size}_{k}_{s}"
                previous=prior["models"]["more_"+key]
                path=FOLDER/"models"/key
                m=json.loads((path/"train.done").read_text())
                assert m["config"]["origin"]==previous["checkpoint"]
                assert previous["checkpoint"]==d.fam.digest(file("two",key))
                assert m["config"]["driver"]==d.fam.digest(d.ROOT/"tools/p15_depth.py")
                assert m["trace"][:16]==previous["trace"]
                assert m["four"]==d.fam.digest(file("four",key))
                assert m["checkpoint"]==d.fam.digest(file("eight",key))
                assert m["exit"]==0
                models[key]=m
                original=prior["models"]["base_"+key]
                assert d.fam.digest(file("base",key))==original["checkpoint"]
                cx=json.loads(file("coupled",key).with_name("train.done").read_text())
                assert cx["config"]["sampling"]==original["config"]["sampling"]
                assert cx["exit"]==0 and cx["checkpoint"]==d.fam.digest(file("coupled",key))
                coupled[key]=cx
    cfg=dict(models=models,coupled=coupled,source=signature(),panels=SPLITS,hardware=False,base=d.fam.digest(OUT/"p15_model_receipt.json"))
    lock=FOLDER/"evaluation.lock"
    if lock.is_file():
        assert json.loads(lock.read_text())==json.loads(json.dumps(cfg))
    else:
        d.record(lock,cfg)
        d.record(FOLDER/"freeze_time.json",dict(time=d.now(),sha=d.fam.digest(lock)))
    d.record(OUT/"p15_depth_receipt.json",cfg)
    print("LOCK",d.fam.digest(lock),len(models),flush=True)


@contextmanager
def active():
    fixed=json.loads((FOLDER/"evaluation.lock").read_text())
    assert fixed["source"]==signature()
    with patch.dict(d.SPLITS,SPLITS),patch.object(d,"WORK",FOLDER):
        yield fixed


def score(panel):
    import torch
    import p15_eval as ev
    from fork.p15_world import WorldFork
    from fork.p15_coupled import Coupled
    previous=json.loads((OUT/"p15_model_receipt.json").read_text())
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with active() as cfg,torch.inference_mode():
        blocks=ev.materialize(panel)
    directory=FOLDER/"scores"/panel
    with d.locked(directory),torch.inference_mode():
        outputs=[]
        chosen=[]
        for key in names():
            p=directory/f"{key}.npz"
            done=p.with_suffix(".done")
            fingerprint=d.fam.digest(FOLDER/"evaluation.lock")
            if done.exists():
                assert json.loads(done.read_text())==dict(lock=fingerprint,sha=d.fam.digest(p),exit=0)
                with np.load(p,allow_pickle=False) as z:
                    outputs.append(z["per"])
                    chosen.append(z["choice"])
                continue
            d.record(directory/"heartbeat.json",dict(key=key,time=d.now()))
            if key in PHYS:
                model=key
            else:
                version,size,k,seed=key.split("_")
                base=f"{size}_{k}_{seed}"
                meta=cfg["models"][base]
                path=file(version,base)
                required={"two":meta["config"]["origin"],"four":meta["four"],"eight":meta["checkpoint"]}
                required["base"]=previous["models"]["base_"+base]["checkpoint"]
                for case in ("coupled","prior","noroute"):
                    required[case]=cfg["coupled"][base]["checkpoint"]
                assert required[version]==d.fam.digest(path)
                state=torch.load(path,weights_only=True,map_location="cpu")
                assert state["step"]==dict(two=2048,four=4096,eight=8192).get(version,1024)
                model=(Coupled if version in ("coupled","prior","noroute") else WorldFork)(size,k)
                model.load_state_dict(state["net"])
                del state
                model=model.cuda().eval()
                if version in ("prior","noroute"):
                    from functools import partial
                    model=partial(model,disable_state=version=="prior",disable_route=version=="noroute")
            out=[ev.evaluate(model,b) for b in blocks]
            metrics,pick,_=[torch.cat(q).cpu().numpy() for q in zip(*out)]
            assert np.isfinite(metrics).all()
            per=metrics.reshape(-1,8,len(ev.FIELDS)).mean(1)
            np.savez(p,per=per,choice=pick.astype("u1"))
            d.record(done,dict(lock=fingerprint,sha=d.fam.digest(p),exit=0))
            outputs.append(per)
            chosen.append(pick.astype("u1"))
            print(panel,key,per[:,:4].mean(0).round(5),flush=True)
            del model,out
        actual=torch.cat([block[-1] for block in blocks]).cpu().numpy()
        dest=OUT/f"p15_depth_{panel}.npz"
        np.savez_compressed(dest,values=np.stack(outputs),chosen=np.stack(chosen),fields=ev.FIELDS,actual=actual,labels=names())
        manifest=dict(exit=0,sha=d.fam.digest(dest),lock=d.fam.digest(FOLDER/"evaluation.lock"),panel=panel)
        d.record(dest.with_suffix(".json"),manifest)
        d.record(directory/"final.done",manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","data","evaluate"))
    p.add_argument("--panel",choices=SPLITS)
    p.add_argument("--worker",type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=="freeze":
        freeze()
    elif a.action=="data":
        with active():
            d.run(a.panel,a.worker,2,True)
            d.run(a.panel,a.worker,2,False)
    else:
        score(a.panel)
