"""A frozen extra 1,024 parents. No fitting. Price and path diagnostics use matching trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,time
import torch
import numpy as np
import p26_core as core
from p19_bench import digest,store_json
from p26_train import configure
from p26_model import SEEDS,batch,plain_integrate,slice_data,tensor
from p27_model import history
from p27_features import simulate
from p28_bank import propose
from p28_fit import load as p28
from p28_eval import norm
from p29_bank import proposals
from p29_fit import load,infer,PHYS
from p29_prices import forecast,price,metrics
from p29_path import update
from p29_recheck_generate import EXTRA

NAMES=["grid","pairvote","vote_value","control","joint","vote","fixed_path","kp_only","inertia_only","friction_only"]
HERE=Path(__file__).resolve()
CODE={k:digest(HERE.with_name(k)) for k in ("p29_recheck.py","p29_recheck_generate.py","p29_fit.py",
       "p29_path.py","p29_bank.py","p29_prices.py")}


@torch.inference_mode()
def run(x,d,b,root,a,nets):
    u=proposals(x,b,a["rx"],a["p"],a["extra"])
    control=dict(a,extra=u["impact_extra"],errors=u["impact_errors"])
    pair=propose(b,a["rx"],a["p"],a["extra"])["pair"]
    old=dict(a,extra=pair[0],errors=pair[1])
    cache={}
    for k,w in (("old",old),("impact",control)):
        z=simulate(d,w,1)
        h=history(dict(w,hist=z["hist"]))
        cache[k]=h,tensor(z["action"]),z["pilot"],norm(h["prior"])
    cache0=cache["old"][2]
    grid=price(cache0[:,:4],a["w"],a["ref"])
    preds=[]
    for models in nets:
        row={"grid":grid}
        h,act,base,prior=cache["old"]
        o,_,g=models["pairvote"](h,act)
        row["pairvote"]=forecast(a,norm(o),g.double().numpy(),base,prior,base)
        h,act,base,prior=cache["impact"]
        for key in ("control","vote_value","joint","vote"):
            weight,z,gate=infer(models[key],h,act)
            w=norm(weight);g=gate.double().numpy()
            def apply(delta=None):
                v=base
                if delta is not None:
                    corrected=plain_integrate(root,control,update(control,delta))
                    v=np.concatenate([base[:,:4],corrected],1)
                return forecast(a,w,g,base,prior,v)
            row[key]=apply(z.numpy() if key in PHYS else None)
            if key=="control":
                row["fixed_path"]=apply()
                for j,name in enumerate(NAMES[7:]):
                    keep=np.zeros_like(z.numpy());keep[:,:,j]=z.numpy()[:,:,j]
                    row[name]=apply(keep)
        preds.append([row[name] for name in NAMES])
    return preds


def one(task):
    x,d,b,c,key,j=task
    configure(5101)
    root=c/"more"/key/"dense"
    while not (root/"bank"/f"fresh_{j:04d}.json").exists():
        if (c/"logs/fresh.exit").exists():raise RuntimeError("fresh cohort missing")
        time.sleep(4)
    core.ROOTS["fresh"]=EXTRA[key]
    a=batch(root,"fresh",j)
    src=root/"fresh"/f"batch_{j:04d}.json"
    assert json.loads(src.read_text())["cfg"]["additional"]==CODE["p29_recheck_generate.py"]
    nets=[]
    for s in SEEDS:
        models={k:load(c,k,s)[0] for k in ("control","vote_value","joint","vote")}
        models["pairvote"]=p28(b,"pairvote",s)[0]
        nets.append(models)
    pred=[run(x,d,b,root,slice_data(a,slice(i,i+16)),nets) for i in range(0,256,16)]
    lab=core.labels(root,"fresh",j)
    values=[];choices=[]
    for i,block in enumerate(pred):
        y=lab["y"][i*16:i*16+16]
        values.append(np.array([[metrics(v[0],y) for v in m] for m in block]))
        choices.append(np.array([[v[1] for v in m] for m in block]))
    print(key,j,flush=True)
    return np.concatenate(values,2),np.concatenate(choices,3),lab["score"],digest(src)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c"):p.add_argument(k,type=Path)
    p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    jobs=[(a.x,a.d,a.b,a.c,key,i) for key in EXTRA for i in range(0,256,32)]
    with ProcessPoolExecutor(a.jobs) as workers:r=list(workers.map(one,jobs))
    z,picks,actual=[np.stack([np.concatenate([t[i] for t in r[j:j+8]],axis=ax)
                    for j in range(0,32,8)]) for i,ax in enumerate((2,3,0))]
    out=a.c/"export/p29_recheck.npz"
    assert not out.exists()
    np.savez_compressed(out,metrics=z.mean(1).astype("f"),dq=z[...,0].astype("f"),
              picks=picks.astype("u1"),actual=actual)
    store_json(out.with_suffix(".json"),dict(code=CODE,sha=digest(out),roots=EXTRA,hardware=False,
       seeds=list(SEEDS),methods=NAMES,source=digest(a.c/"export/p29_joint.json"),
       protocol=digest(HERE.parents[1]/"experiments/phase1/p29_recheck_plan.md"),inputs=[t[3] for t in r]))
    print("PASS all four recheck roots")
