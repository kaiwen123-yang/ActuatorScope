"""Single-history offline inference for the P26 simulator ABI. No label files, device or CAN API."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import p21_cache as pc
from p19_bench import digest
from p26_core import profiles
from p26_model import observed,altered,plain_integrate,SEEDS
from p26_paired import architecture
from p25_prepare import reconstruct

KEYS={"rx":(240,8),"plan":(7,200),"gain":(7,),"ref":(200,)}
ROOT=Path(__file__).resolve().parents[1]


def validate(d):
    if set(d)!=set(KEYS):
        raise ValueError("input must contain only rx, plan, gain, ref")
    if any(d[k].shape!=shape or not np.isfinite(d[k]).all() for k,shape in KEYS.items()):
        raise ValueError("unexpected shape or nonfinite value")
    a=d["rx"]
    if not np.isin(a[:,4],[0.,1.]).all() or not np.allclose(a[:,3],.002) or np.any(a[:,7]!=0.):
        raise ValueError("P26 fixed age, missing flag or view mismatch")
    if np.sum(a[:,4]==0)<2 or np.any(a[:3,4]!=1.) or np.any(a[:,6]<=0):
        raise ValueError("insufficient or inconsistent received observations")


def history_fit(root,rx):
    h=np.ascontiguousarray(rx[None],dtype=np.float64)
    valid=h[:,:,4]==0
    a=h.copy()
    a[:,:,1:][~valid]=0.
    a[:,:,4]=~valid
    p=np.empty((1,4,16));x=np.empty((1,4,19));w=np.empty((1,4));diff=np.empty((1,11,480))
    assert pc.native(root).p21_prior(1,*(r.ctypes.data for r in (pc.BANK,a,p,x,w,diff)))==0
    info,_=pc.evidence(diff,valid)
    arr=dict(p=p,w=w,rx=h,info=info)
    extra,err=profiles(root,arr)
    return dict(**arr,extra=extra,errors=err)


def fitted(root,mode,seed):
    v=json.loads((ROOT/"results/p26_repeat.json").read_text())
    rec=next(r for r in v["models"] if r["model"]==mode and r["seed"]==seed)
    path=root/"private"/"fits"/f"{mode}_{seed}"/"final.pt"
    if digest(path)!=rec["sha"]:
        raise ValueError("model bytes do not match the released experiment receipt")
    net=architecture(mode)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()


@torch.inference_mode()
def predict(root,d,net):
    validate(d)
    a=history_fit(root,d["rx"])
    w,z=net(observed(a))
    w=w.double().numpy()[0]
    extra=altered(a["extra"],z.numpy())
    candidates=[a["p"],extra]
    states=[reconstruct(pc.native(root),a["rx"],p)[0] for p in candidates]
    # These are the first accesses to future plans in the model.
    a.update(plan=d["plan"][None],gain=d["gain"][None])
    y=np.concatenate([plain_integrate(root,a,p) for p in candidates],axis=1)[0]
    pred=np.einsum("w,wbtc->btc",w,y)
    score=np.sqrt(np.mean((pred[...,0]-d["ref"][None])**2,1))*1000
    return dict(parameters=np.concatenate(candidates,axis=1)[0],state=np.concatenate(states,axis=1)[0],
                weights=w,worlds=y,load_angle_rad=pred[...,0],iq_A=pred[...,1],shaft_Nm=pred[...,2],
                contrast=pred[1:]-pred[:1],cost_mrad=score,index=np.argmin(score))


def check(root):
    # Uses the first 8 simulated histories in the second root, no test responses.
    p=root/"repeat/dense/fresh/batch_0000.npz"
    saved=json.loads(p.with_suffix(".json").read_text())
    assert digest(p)==saved["sha"]
    with np.load(ROOT/"results/p26_repeat.npz",allow_pickle=False) as z:
        picks=z["picks"]
    with np.load(p,allow_pickle=False) as f:
        x={k:f[k] for k in KEYS}
        count=0
        for s,seed in enumerate(SEEDS):
            for name,ix in (("longvote",5),("longjoint",6),("interaction",7)):
                net=fitted(root,name,seed)
                for row in range(8):
                    sample={k:v[row] for k,v in x.items()}
                    z=predict(root,sample,net)
                    assert z["index"]==picks[s,0,ix,row]
                    np.testing.assert_allclose(z["weights"].sum(),1.,atol=5e-7)
                    count+=1
                    if row==0:
                        change=sample["plan"].copy();change[:,120:]+=.006
                        alt=predict(root,dict(sample,plan=change),net)
                        for k in ("weights","parameters","state"):
                            np.testing.assert_array_equal(z[k],alt[k])
                        np.testing.assert_array_equal(z["worlds"][:,:,:120],alt["worlds"][:,:,:120])
                        swapped=dict(sample,rx=sample["rx"].copy())
                        invalid=swapped["rx"][:,4]!=0.
                        swapped["rx"][invalid,1]=123.
                        swapped["rx"][invalid,5]=-99.
                        zz=predict(root,swapped,net)
                        np.testing.assert_array_equal(zz["worlds"],z["worlds"])
                        np.testing.assert_array_equal(zz["weights"],z["weights"])
        try:
            validate(dict(sample,theta=np.zeros(6)))
        except ValueError:pass
        else:raise AssertionError("label rejection")
    print("PASS",count,"single-history choices and 9 suffix/missing-value checks")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--input",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--mode",choices=["longjoint","longvote","interaction"],default="longjoint")
    p.add_argument("--seed",type=int,choices=SEEDS,default=5101)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.check:
        check(a.root)
    else:
        if not a.input or not a.out:p.error("supply --input and --out")
        with np.load(a.input,allow_pickle=False) as f:data={k:f[k] for k in f.files}
        net=fitted(a.root,a.mode,a.seed)
        result=predict(a.root,data,net)
        with a.out.open("xb") as f:np.savez_compressed(f,**result)
        print("offline predicted costs in mrad",result["cost_mrad"],"argmin",result["index"])
