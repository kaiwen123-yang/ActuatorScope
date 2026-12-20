"""Evaluate the fixed dense and coarse roots; do not mix the views as independent trials."""
import argparse,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import p26_core as core
from p26_eval import predict,decide,networks,metric,FIELDS
from p26_model import SEEDS,observed,batch,plain_integrate,altered,slice_data
from p26_repeat import SEED,PANELS
from p26_train import configure
from p26_paired import KINDS,STEPS,architecture,grouping
from p19_bench import digest,store_json

NAMES=("grid","physical8","guided","vote","bounded",*KINDS)


def fitted(root,seed):
    nets=networks(root,seed)
    kept={k:nets[k] for k in ("guided","vote","bounded")}
    receipts=[]
    for k in KINDS:
        folder=root/"private"/"fits"/f"{k}_{seed}"
        f=folder/"final.pt"
        r=json.loads((folder/"done.json").read_text())
        assert r["sha"]==digest(f) and r["history"][-1][0]==STEPS==1024
        assert r["cfg"]["order"]==hashlib.sha256(grouping(seed).tobytes()).hexdigest()
        assert r["cfg"]["train"]==19122001
        model=architecture(k)
        model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
        kept[k]=model.eval()
        receipts.append(dict(model=k,seed=seed,sha=r["sha"],order=r["cfg"]["order"],
                history=r["history"],inputs=r["cfg"]["inputs"],params=r["parameters"]))
    return kept,receipts


@torch.inference_mode()
def estimates(root,a,nets):
    base=plain_integrate(root,a,a["p"])
    new=plain_integrate(root,a,a["extra"])
    histories=observed(a)
    options=np.concatenate([a["p"],a["extra"]],1)
    grid=np.column_stack([a["w"],np.zeros_like(a["w"])])
    worlds=np.concatenate([base,new],1)
    result=[decide(worlds,w,options,a["ref"]) for w in (grid,histories["prior"].double().numpy())]
    for k in NAMES[2:]:
        w,z=nets[k](histories)
        p=altered(a["extra"],z.numpy())
        if k in ("vote","longvote"):
            np.testing.assert_allclose(p,a["extra"],rtol=1.e-10,atol=1.e-9)
            tr=new
        else:tr=plain_integrate(root,a,p)
        result.append(decide(np.concatenate([base,tr],1),w.double().numpy(),
                       np.concatenate([a["p"],p],1),a["ref"]))
    return result


def one(args):
    root,seed,out=args
    configure(seed)
    core.ROOTS["fresh"]=SEED
    nets,receipt=fitted(root,seed)
    values=[];cross=[];picks=[];hashes=[]
    for name in PANELS:
        path=root/"repeat"/name
        sm=[];sn=[];ps=[]
        for j in range(0,256,32):
            a=batch(path,"fresh",j)
            if name=="coarse":
                valid=a["rx"][:,:,4]==0
                assert (valid.sum(1)==12).all()
                np.testing.assert_allclose(a["rx"][:,:,6][valid],np.deg2rad(.1))
            outputs=[estimates(path,slice_data(a,slice(k,k+32)),nets) for k in range(0,256,32)]
            y=core.labels(path,"fresh",j)
            hashes.append(digest(path/"bank"/f"fresh_{j:04}.json"))
            a0=[];a1=[];a2=[]
            for i in range(len(NAMES)):
                item=[np.concatenate([g[i][index] for g in outputs]) for index in range(5)]
                m,v=metric(item,y)
                a0.append(m);a1.append(v);a2.append(item[1])
            sm.append(np.stack(a0));sn.append(np.stack(a1));ps.append(np.stack(a2))
            print(seed,name,j,flush=True)
        values.append(np.concatenate(sm,1));cross.append(np.concatenate(sn,1));picks.append(np.concatenate(ps,1))
    file=out/f"repeat_{seed}.npz"
    np.savez_compressed(file,metrics=np.stack(values).astype("f"),interaction=np.stack(cross).astype("f"),
                        picks=np.stack(picks).astype("u1"))
    store_json(file.with_suffix(".json"),dict(sha=digest(file),fits=receipt,inputs=hashes))
    return seed


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path);cli.add_argument("out",type=Path)
    a=cli.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        assert list(pool.map(one,[(a.work,s,a.out) for s in SEEDS]))==list(SEEDS)
    arrays=[];fits=[];inputs=[]
    for s in SEEDS:
        f=a.out/f"repeat_{s}.npz"
        v=json.loads(f.with_suffix(".json").read_text())
        assert v["sha"]==digest(f)
        if inputs:assert inputs==v["inputs"]
        inputs=v["inputs"]
        fits.extend(v["fits"])
        arrays.append(np.load(f,allow_pickle=False))
    path=a.out/"p26_repeat.npz"
    np.savez_compressed(path,**{key:np.stack([c[key] for c in arrays]) for key in ("metrics","interaction","picks")})
    code={k:digest(Path(__file__).with_name(k)) for k in ("p26_repeat.py","p26_repeat_eval.py","p26_paired.py")}
    store_json(path.with_suffix(".json"),dict(sha=digest(path),inputs=inputs,models=fits,labels=list(NAMES),
               views=list(PANELS),seed=SEED,hardware=False,fields=list(FIELDS),code=code))
    print("PASS paired roots, 9 new fits and 9 frozen fits")
