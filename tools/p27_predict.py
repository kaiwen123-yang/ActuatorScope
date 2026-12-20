"""Offline P27 inference. References and commands are the only future inputs."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from p19_bench import digest
from p26_predict import KEYS,validate,history_fit,fitted
from p26_model import tensor,plain_integrate,altered,SEEDS
from p25_prepare import reconstruct
from p26_core import pc
from p27_model import ActionWorld,history,MODES
from p27_features import simulate
from p27_eval import mean

RES=Path(__file__).resolve().parents[1]/"results"


def get(x,d,k,s):
    receipt=json.loads((RES/"p27_results.json").read_text())
    row=next(r for r in receipt["fits"] if r["variant"]==k and r["seed"]==s)
    f=d/"private/fits"/f"{k}_{s}/final.pt"
    assert digest(f)==row["sha"]
    model=ActionWorld(k)
    model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    teach=fitted(x,"longvote",s) if k=="locked" else None
    return model.eval(),teach


@torch.inference_mode()
def predict(x,d,sample,model,teacher=None):
    validate(sample)
    obs=history_fit(x,sample["rx"])
    a=dict(obs,plan=sample["plan"][None],gain=sample["gain"][None])
    raw=simulate(d,a,1)
    h=history(dict(obs,hist=raw["hist"]))
    fixed=teacher(h)[0] if teacher is not None else None
    if (fixed is None)!=(model.variant!="locked"):raise ValueError("teacher mismatch")
    w,z,g=model(h,tensor(raw["action"]),fixed)
    base=(fixed if fixed is not None else h["prior"]).double().numpy()
    base/=base.sum(1,keepdims=True)
    w=w.double().numpy();w/=w.sum(1,keepdims=True)
    g=g.double().numpy()
    par=altered(obs["extra"],z.numpy())
    paths=raw["pilot"].copy()
    if model.variant!="vote":paths[:,4:]=plain_integrate(x,a,par)
    states=raw["cut"][0].astype(float)
    states[4:]=reconstruct(pc.native(x),obs["rx"],par)[0][0]
    first=mean(base,raw["pilot"])
    y=(first+g[...,None]*(mean(w,paths)-first))[0]
    cost=np.sqrt(np.mean((y[...,0]-sample["ref"][None])**2,axis=1))*1000
    return dict(params=np.concatenate([a["p"],par],axis=1)[0],states=states,weights=w[0],prior=base[0],
                pilot=raw["pilot"][0],worlds=paths[0],activation=raw["hist"][0,:,:,:6],
                sensitivity=raw["action"][0,:,:,:6],gate=g[0],q_rad=y[...,0],iq_A=y[...,1],
                shaft_Nm=y[...,2],contrast=y[1:]-y[:1],cost_mrad=cost,index=np.argmin(cost))


def verify(x,d):
    meta=json.loads((RES/"p27_results.json").read_text())
    with np.load(RES/"p27_results.npz",allow_pickle=False) as f:ids=f["picks"]
    count=0
    for s,seed in enumerate(SEEDS):
        for k in ("vote","joint","locked"):
            net,teacher=get(x,d,k,seed)
            for i,view in enumerate(("dense","coarse")):
                path=d/"new"/view/"fresh/batch_0000.npz"
                assert digest(path)==json.loads(path.with_suffix(".json").read_text())["sha"]
                with np.load(path,allow_pickle=False) as f:
                    inputs={key:f[key] for key in KEYS}
                for j in (0,3,8,27):
                    sample={key:t[j].copy() for key,t in inputs.items()}
                    pred=predict(x,d,sample,net,teacher)
                    assert pred["index"]==ids[i,s,meta["methods"].index(k),j]
                    assert np.isfinite(pred["worlds"]).all() and pred["worlds"].shape==(8,7,200,3)
                    assert np.isfinite(pred["gate"]).all()
                    if j==0:
                        sample["plan"][:,105:]+=.04
                        sample["gain"][2]+=.23
                        sample["plan"][2]-=.08
                        sample["ref"]*=0.
                        new=predict(x,d,sample,net,teacher)
                        for name in ("states","weights","activation","params"):
                            np.testing.assert_array_equal(pred[name],new[name])
                        for name in ("q_rad","iq_A","shaft_Nm","gate","sensitivity"):
                            np.testing.assert_allclose(pred[name][3:,:105],new[name][3:,:105],atol=1.e-7)
                        if k=="locked":np.testing.assert_array_equal(pred["weights"],pred["prior"])
                    count+=1
    print("PASS",count,"batch decisions and 18 prefix/order/teacher tests")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("x",type=Path);cli.add_argument("d",type=Path)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--input",type=Path);cli.add_argument("--out",type=Path)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=5101)
    cli.add_argument("--mode",choices=MODES,default="joint")
    a=cli.parse_args()
    torch.set_num_threads(1)
    if a.check:verify(a.x,a.d)
    else:
        if a.input is None or a.out is None:cli.error("supply --input and --out")
        with np.load(a.input,allow_pickle=False) as f:sample={k:f[k] for k in f.files}
        pred=predict(a.x,a.d,sample,*get(a.x,a.d,a.mode,a.seed))
        with a.out.open("xb") as f:np.savez_compressed(f,**pred)
        print("offline predicted costs mrad",pred["cost_mrad"],"index",pred["index"])
