"""Single-history simulation ABI. No evaluation labels, device commands or batch ranking at deployment."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from p26_predict import KEYS,validate,history_fit
from p26_model import SEEDS
from p26_score import RES,sha
from p30_head import choose,load,NAMES,CODE
from p30_features import proposals,run_bank,models,TEST


def get(c,t,seed):
    m=json.loads((RES/"p30_policy.json").read_text())
    assert m["code"]==CODE and not m["hardware"]
    i=SEEDS.index(seed)
    return models(c)[i],load(t,m,seed),m["rules"][i]


def predict(x,d,b,sample,pair,nets,rules):
    validate(sample)
    a=history_fit(x,sample["rx"])
    raw=proposals(x,b,a["rx"],a["p"],a["extra"])
    a.update(plan=sample["plan"][None],gain=sample["gain"][None],ref=sample["ref"][None])
    forecasts,_=run_bank(d,x,a,raw,"impact",[pair])
    feat,prices,y=forecasts[0]
    view="coarse" if np.isclose(sample["rx"][0,6],np.deg2rad(.1),rtol=1.e-6,atol=1.e-10) else "dense"
    picked,candidates=choose(feat,nets,rules[view],quota=False)
    x0=feat[0,:,0]
    result=dict(q_rad=y[0,1,:,:,0],iq_A=y[0,1,:,:,1],shaft_Nm=y[0,1,:,:,2],
        vote_expected_mrad=prices[0,0,:,0],control_expected_mrad=prices[0,1,:,0],
        vote_mean_mrad=prices[0,0,:,1],control_mean_mrad=prices[0,1,:,1],
        choice=int(picked[5,0]),vote_id=int(picked[0,0]),control_id=int(picked[1,0]),
        alternative_id=int(candidates["risk"][0][0]),alternative_score=float(candidates["risk"][1][0]),
        cutoff=rules[view]["risk"]["cut"],allow_switch=rules[view]["risk"]["q"]>0.,
        vote_margin_mrad=np.sort(x0)[1]-x0.min(),proposal_index=raw["impact_index"][0],
        peak_iq_A=np.abs(y[0,1,:,:,1]).max(1),peak_shaft_Nm=np.abs(y[0,1,:,:,2]).max(1))
    assert all(np.isfinite(v).all() for v in result.values())
    return result,picked[:,0]


def verify(x,d,b,c,t):
    path=RES/"p30_policy.npz"
    assert sha(path)==json.loads(path.with_suffix(".json").read_text())["sha"]
    with np.load(path,allow_pickle=False) as f:ids=f["choices"]
    count=positive=checks=0
    for j,s in enumerate(SEEDS):
        resources=get(c,t,s)
        for i,panel in enumerate(TEST):
            root=t/"new"/Path(*panel.split("_"))/"fresh"
            different=np.flatnonzero(ids[i,j,5]!=ids[i,j,0])
            contrast=np.flatnonzero(ids[i,j,0]!=ids[i,j,1])
            examples=[0,19]
            if len(different):examples.append(int(different[0]))
            if len(contrast):examples.append(int(contrast[0]))
            for q in sorted(set(examples)):
                f=root/f"batch_{q//256*32:04d}.npz"
                assert sha(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
                with np.load(f,allow_pickle=False) as v:sample={k:v[k][q%256].copy() for k in KEYS}
                out,p=predict(x,d,b,sample,*resources)
                np.testing.assert_array_equal(p,ids[i,j,:len(p),q])
                count+=1
                positive+=int(out["choice"]!=out["vote_id"])
                if q==0:
                    sample["plan"][2]+=.046
                    sample["plan"][:,99:]-=.031
                    sample["ref"][:]=.02
                    alt,_=predict(x,d,b,sample,*resources)
                    np.testing.assert_array_equal(alt["proposal_index"],out["proposal_index"])
                    for k in ("q_rad","iq_A","shaft_Nm"):
                        np.testing.assert_allclose(alt[k][[0,1,3,4,5,6],:99],out[k][[0,1,3,4,5,6],:99],atol=1.e-7)
                    checks+=1
        print("PASS",s,count,positive,checks,flush=True)
    print("PASS individual cases, changed choices and prefix checks",count,positive,checks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b","c","t"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,default=5101)
    p.add_argument("--input",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    if a.check:verify(a.x,a.d,a.b,a.c,a.t)
    else:
        if a.input is None or a.out is None:p.error("supply --input and --out")
        with np.load(a.input,allow_pickle=False) as f:obs={k:f[k] for k in f.files}
        result,_=predict(a.x,a.d,a.b,obs,*get(a.c,a.t,a.seed))
        with a.out.open("xb") as f:np.savez_compressed(f,**result)
        print("offline vote, joint, decision",result["vote_id"],result["control_id"],result["choice"])
