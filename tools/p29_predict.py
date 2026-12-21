"""Single simulated history. No future telemetry, command output, network, or device interfaces."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import p21_cache as pc
from p19_bench import digest,store_json
from p25_prepare import reconstruct
from p26_predict import KEYS,validate,history_fit
from p26_model import plain_integrate,tensor,SEEDS
from p27_model import history
from p27_features import simulate
from p28_eval import norm,mean
from p29_bank import proposals,PANELS
from p29_fit import load,MODES,PHYS,infer
from p29_path import update
from p29_prices import RES


def weights(c,mode,s):
    net,r=load(c,mode,s)
    assert r in json.loads((RES/"p29_joint.json").read_text())["models"]
    return net


@torch.inference_mode()
def predict(x,d,b,sample,model,mode):
    validate(sample)
    a=history_fit(x,sample["rx"])
    banks=proposals(x,b,a["rx"],a["p"],a["extra"])
    name="fit" if mode=="fit_vote" else "impact"
    a.update(extra=banks[name+"_extra"],errors=banks[name+"_errors"],
             plan=sample["plan"][None],gain=sample["gain"][None])
    raw=simulate(d,a,1)
    h=history(dict(a,hist=raw["hist"]))
    post,delta,g=infer(model,h,tensor(raw["action"]))
    w=norm(post);g=g.double().numpy()
    original=raw["pilot"]
    nominal=mean(norm(h["prior"]),original)
    paths=original.copy()
    par=a["extra"]
    states=raw["cut"][0].astype(float)
    if mode in PHYS:
        par=update(a,delta.numpy())
        paths[:,4:]=plain_integrate(x,a,par)
        states[4:]=reconstruct(pc.native(x),a["rx"],par)[0][0]
    blended=nominal[:,None]+g[:,None,:,:,None]*(paths-nominal[:,None])
    y=mean(w,blended)[0]
    by_world=1000.*np.sqrt(((blended[0,...,0]-sample["ref"][None,None])**2).mean(-1))
    aggregate=1000.*np.sqrt(((y[...,0]-sample["ref"][None])**2).mean(-1))
    # Keep the exact summation order of the batched price() for tied responses.
    expected=np.einsum("bw,bwk->bk",w,by_world[None])[0]
    assert np.all(expected>=aggregate-1.e-7)
    output=dict(q_rad=y[...,0],iq_A=y[...,1],shaft_Nm=y[...,2],log_step=delta[0].numpy() if mode in PHYS else
             np.zeros((4,3)),prior=norm(h["prior"])[0],weights=w[0],gate=g[0],params=np.concatenate([a["p"],par],1)[0],
             states=states,indices=banks[name+"_index"][0],activation=raw["hist"][0,:,:,:6],
             sensitivity=raw["action"][0,:,:,:6],physical_paths=paths[0],per_world_mrad=by_world,
             mean_mrad=aggregate,expected_mrad=expected,mean_id=int(aggregate.argmin()),cost_id=int(expected.argmin()),
             peak_iq_A=np.abs(y[...,1]).max(1),peak_shaft_Nm=np.abs(y[...,2]).max(1))
    assert all(np.isfinite(z).all() for z in output.values())
    return output


def sample(c,phase,panel,i):
    folder=c/"new"/Path(*panel.split("_")) if phase=="joint" else c/"more"/panel/"dense"
    path=folder/"fresh"/f"batch_{i//256*32:04d}.npz"
    assert digest(path)==json.loads(path.with_suffix(".json").read_text())["sha"]
    with np.load(path,allow_pickle=False) as z:return {k:z[k][i%256].copy() for k in KEYS}


def check(x,d,b,c):
    n=0;tests=0
    for phase in ("joint","recheck"):
        f=RES/f"p29_{phase}.npz"
        info=json.loads(f.with_suffix(".json").read_text())
        assert digest(f)==info["sha"]
        panels=info["panels"] if phase=="joint" else list(info["roots"])
        names=info["names"] if phase=="joint" else info["methods"]
        with np.load(f,allow_pickle=False) as z:p=z["picks"]
        for mode in MODES:
            if mode not in names:continue
            for idx,s in enumerate(SEEDS):
                net=weights(c,mode,s)
                for i,a in enumerate(panels):
                    chosen=p[i,idx,names.index(mode)]
                    changes=np.flatnonzero(chosen[0]!=chosen[1])
                    for j in (0,int(changes[0]) if len(changes) else 41):
                        obs=sample(c,phase,a,j)
                        result=predict(x,d,b,obs,net,mode)
                        assert result["mean_id"]==chosen[0,j] and result["cost_id"]==chosen[1,j],(a,mode,s,j)
                        n+=1
                        if phase=="joint" and j==0 and mode in ("control","vote_value"):
                            obs["plan"][:,106:]-=.02
                            obs["plan"][1]+=.04;obs["ref"][:]=0.
                            alt=predict(x,d,b,obs,net,mode)
                            for k in ("params","states","weights","prior","activation","indices"):
                                np.testing.assert_array_equal(result[k],alt[k])
                            for k in ("q_rad","iq_A","shaft_Nm","gate","sensitivity"):
                                np.testing.assert_allclose(result[k][2:,:106],alt[k][2:,:106],atol=1.e-7)
                            tests+=1
        print("PASS",phase,n,"cumulative cases,",tests,"isolation tests",flush=True)


def examples(x,d,b,c):
    f=RES/"p29_recheck.npz"
    meta=json.loads(f.with_suffix(".json").read_text())
    assert digest(f)==meta["sha"]
    with np.load(f,allow_pickle=False) as z:
        truth=z["actual"];p=z["picks"]
    picks=[p[:,:,meta["methods"].index(k),1] for k in ("vote_value","control")]
    costs=[truth[np.arange(4)[:,None,None],np.arange(2048),v] for v in picks]
    delta=costs[1]-costs[0]
    out=[]
    for key,j in (("worst",delta.argmax()),("best",delta.argmin())):
        i,s,t=map(int,np.unravel_index(j,delta.shape))
        data=sample(c,"recheck",f"fresh{i+1}",t)
        r=dict(kind=key,root=29122105+i,seed=SEEDS[s],history=t,parent=t//8,gap=float(delta[i,s,t]),
               actual_mrad=truth[i,t].tolist())
        for index,k in enumerate(("vote_value","control")):
            y=predict(x,d,b,data,weights(c,k,SEEDS[s]),k)
            assert y["cost_id"]==picks[index][i,s,t]
            r[k]=dict(choice=y["cost_id"],mean_choice=y["mean_id"],nominal=y["mean_mrad"].tolist(),
                      expected=y["expected_mrad"].tolist(),max_abs_step=np.abs(y["log_step"]).max(0).tolist())
        out.append(r)
    dst=c/"export/p29_cases.json"
    assert not dst.exists()
    store_json(dst,dict(code=digest(Path(__file__)),source=digest(f),examples=out,hardware=False))
    print("PASS individual extreme cases")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c"):cli.add_argument(k,type=Path)
    cli.add_argument("--mode",choices=MODES,default="control")
    cli.add_argument("--seed",type=int,choices=SEEDS,default=5101)
    cli.add_argument("--input",type=Path);cli.add_argument("--out",type=Path)
    cli.add_argument("--check",action="store_true");cli.add_argument("--examples",action="store_true")
    a=cli.parse_args()
    torch.set_num_threads(1)
    if a.check:check(a.x,a.d,a.b,a.c)
    elif a.examples:examples(a.x,a.d,a.b,a.c)
    else:
        if a.input is None or a.out is None:cli.error("supply --input and --out")
        with np.load(a.input,allow_pickle=False) as f:obs={k:f[k] for k in f.files}
        y=predict(a.x,a.d,a.b,obs,weights(a.c,a.mode,a.seed),a.mode)
        with a.out.open("xb") as out:np.savez_compressed(out,**y)
        print("offline mean and expected choices",y["mean_id"],y["cost_id"])
