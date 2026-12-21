"""Secondary P28 evaluation. Thresholds use P27 predictions only, fixed before fresh scoring."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import p26_core as core
from p26_train import configure
from p26_model import batch,tensor,altered,plain_integrate,slice_data
from p28_bank import propose,VIEWS
from p28_confirm_generate import SEEDS as EXTRA
from p28_fit import load,SEEDS
from p28_eval import history,simulate,mean,norm,cost,value_inputs
from p28_value import network,proposals,data,QUOTA
from p19_bench import digest,store_json

NAMES=["vote","point","expectation","negative","learned","joint","joint_point","exact41","joint41"]
CODE={k:digest(Path(__file__).with_name(k)) for k in ("p28_confirm.py","p28_confirm_generate.py",
                                 "p28_value.py","p28_eval.py","p28_bank.py")}
PANELS=[k+"_"+v for k in EXTRA for v in VIEWS]


def normalized(feat):
    base=feat[:,:,0].argmin(1)
    v=feat[:,:,2]/(.1+feat[:,:,3])
    v[np.arange(len(v)),base]=np.inf
    j=v.argmin(1)
    return base,j,v[np.arange(len(v)),j]


def rules(b):
    limits=[]
    for v in VIEWS:
        cuts=[]
        for i in range(3):
            f=b/"cache"/f"risk_cal_{v}.npz"
            assert digest(f)==json.loads((b/"export/p28_world.json").read_text())["risk"]["cal_"+v]
            with np.load(f,allow_pickle=False) as z:feat=z["feat"][i]
            val=normalized(feat)[2]
            cuts.append(min(float(np.sort(val)[QUOTA-1]),0.))
        limits.append(cuts)
    return limits


def getnets(b):
    nets=[];old=json.loads((b/"export/p28_value.json").read_text())
    for i,s in enumerate(SEEDS):
        models={k:load(b,k,s)[0] for k in ("pairvote","joint")}
        v=[]
        for j in (0,1):
            f=b/"private/value"/f"{s}_{j}.pt"
            assert digest(f)==next(r["sha"] for r in old["models"] if r["seed"]==s and r["without_sensitivity"]==bool(j))
            rec=torch.load(f,map_location="cpu",weights_only=True)
            net=network()
            net.load_state_dict(rec["net"])
            v.append((net.eval(),rec["mu"].numpy(),rec["sd"].numpy()))
        nets.append((models,v))
    return nets,old["rules"]


@torch.inference_mode()
def predict(d,root,a,nets,limits,learned,vi):
    raw=simulate(d,a,1)
    h=history(dict(a,hist=raw["hist"]))
    base=raw["pilot"]
    prior=mean(norm(h["prior"]),base)
    outputs=[]
    for i,(model,values) in enumerate(nets):
        response=[];contrasts=[]
        for k in ("pairvote","joint"):
            w,z,g=model[k](h,tensor(raw["action"]))
            w=norm(w)
            g=g.double().numpy()
            worlds=base if k=="pairvote" else np.concatenate([base[:,:4],
                      plain_integrate(root,a,altered(a["extra"],z.numpy()))],axis=1)
            y=prior+g[...,None]*(mean(w,worlds)-prior)
            c=cost(y,a["ref"])
            wc=1000.*np.sqrt(np.mean((worlds[...,0]-a["ref"][:,None,None])**2,-1))
            feat=value_inputs(c,wc,worlds,w,raw["action"],h,g)
            anchor,action,val=normalized(feat)
            point=np.where(val<limits[vi][i],action,anchor)
            if k=="pairvote":
                expected=np.einsum("bw,bwk->bk",w,wc).argmin(1)
                other,methods=proposals(feat,*values)
                np.testing.assert_array_equal(anchor,other)
                np.testing.assert_array_equal(action,methods[1][0])
                switch,score=methods[3]
                choose=np.where(score<=learned[i][vi][1]["cut"],switch,anchor)
                response.extend([anchor,point,expected,np.where(val<0.,action,anchor),choose])
            else:response.extend([anchor,point])
            contrasts.append(np.column_stack([action,val]))
        outputs.append((np.stack(response),np.stack(contrasts)))
    return np.stack([r[0] for r in outputs]),np.stack([r[1] for r in outputs])


def worker(task):
    d,b,key,view,start,cuts=task
    configure(5101);core.ROOTS["fresh"]=EXTRA[key]
    root=b/"confirm"/key/view
    nets,rules0=getnets(b)
    ids=[];values=[];truth=[]
    for j in range(start,start+128,32):
        a=batch(root,"fresh",j)
        kinds=propose(b,a["rx"],a["p"],a["extra"])
        a.update(extra=kinds["pair"][0],errors=kinds["pair"][1])
        for t in range(0,256,16):
            picks,ranks=predict(d,root,slice_data(a,slice(t,t+16)),nets,cuts,rules0,VIEWS.index(view))
            ids.append(picks);values.append(ranks)
        truth.append(core.labels(root,"fresh",j)["score"])
        print(key,view,j,flush=True)
    return np.concatenate(ids,2),np.concatenate(values,2),np.concatenate(truth)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("d",type=Path);p.add_argument("b",type=Path);p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    cuts=rules(a.b);print("P27 calibration only",cuts,flush=True)
    tasks=[(a.d,a.b,k,v,j,cuts) for k in EXTRA for v in VIEWS for j in (0,128)]
    with ProcessPoolExecutor(a.jobs) as pool:parts=list(pool.map(worker,tasks))
    raw,order,actual=[np.stack([np.concatenate([parts[j][i],parts[j+1][i]],axis=2 if i!=2 else 0)
                              for j in range(0,8,2)]) for i in range(3)]
    for i in (0,2):np.testing.assert_array_equal(actual[i],actual[i+1])
    matched=raw[:,:,[0,5],:].copy()
    for panel in range(4):
        for s in range(3):
            for model in range(2):
                values=order[panel,s,model]
                ix=np.argsort(values[:,1],kind="stable")[:QUOTA]
                matched[panel,s,model,ix]=values[ix,0].astype(int)
    path=a.b/"export/p28_confirm.npz"
    assert not path.exists()
    np.savez_compressed(path,actual=actual[::2],picks=np.concatenate([raw,matched],2).astype("u1"),ranking=order)
    store_json(path.with_suffix(".json"),dict(sha=digest(path),code=CODE,panels=PANELS,seeds=list(SEEDS),
                roots=EXTRA,methods=NAMES,thresholds=cuts,hardware=False,
                source=digest(a.b/"export/p28_value.json")))
    print("PASS two fresh estimates")
