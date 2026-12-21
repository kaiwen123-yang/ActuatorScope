"""P28 single observation, seven simulated candidate responses, independent offline decision checks."""
from pathlib import Path
import argparse,json
import torch
import numpy as np
from p19_bench import digest
from p26_predict import validate,history_fit,KEYS
from p28_fit import SEEDS,load
from p28_bank import propose
from p28_eval import mean,history,simulate,tensor,altered,plain_integrate,cost,norm,value_inputs,RES
from p28_value import network,score
from p28_confirm import normalized
from p25_prepare import reconstruct
import p21_cache as pc


def models(b,mode,s):
    net,receipt=load(b,mode,s)
    registered=json.loads((RES/"p28_world.json").read_text())
    assert receipt in registered["models"]
    v=json.loads((RES/"p28_value.json").read_text())
    cal=json.loads((RES/"p28_confirm.json").read_text())
    assert cal["source"]==digest(RES/"p28_value.json")
    seed=SEEDS.index(s)
    cut=np.asarray(cal["thresholds"])[:,seed]
    if mode!="pairvote":return net,None,None,cut
    f=b/"private/value"/f"{s}_0.pt"
    assert digest(f)==next(t["sha"] for t in v["models"] if t["seed"]==s and not t["without_sensitivity"])
    ck=torch.load(f,map_location="cpu",weights_only=True)
    actor=network()
    actor.load_state_dict(ck["net"])
    return net,(actor.eval(),ck["mu"].numpy(),ck["sd"].numpy()),[w[1]["cut"] for w in v["rules"][seed]],cut


@torch.inference_mode()
def predict(x,d,b,sample,net,actor,rules,cuts):
    validate(sample)
    rx=sample["rx"]
    obs=history_fit(x,rx)
    vi=int(np.isclose(rx[0,6],np.deg2rad(.1),rtol=1.e-6,atol=1.e-10))
    extra,errors,ix,_=propose(b,obs["rx"],obs["p"],obs["extra"])["pair"]
    a=dict(obs,extra=extra,errors=errors,plan=sample["plan"][None],gain=sample["gain"][None])
    z=simulate(d,a,1)
    h=history(dict(a,hist=z["hist"]))
    w,theta,g=net(h,tensor(z["action"]))
    w=norm(w);g=g.double().numpy()
    origin=mean(norm(h["prior"]),z["pilot"])
    paths=z["pilot"].copy()
    states=z["cut"][0].astype(float)
    par=extra
    if net.variant!="vote":
        par=altered(extra,theta.numpy())
        paths[:,4:]=plain_integrate(x,a,par)
        states[4:]=reconstruct(pc.native(x),obs["rx"],par)[0][0]
    y=origin+g[...,None]*(mean(w,paths)-origin)
    c=cost(y,sample["ref"][None])
    wc=1000.*np.sqrt(((paths[...,0]-sample["ref"][None,None,None])**2).mean(-1))
    feat=value_inputs(c,wc,paths,w,z["action"],h,g)
    base,k,r=normalized(feat)
    point=np.where(r<cuts[vi],k,base)
    out=dict(q_rad=y[0,...,0],iq_A=y[0,...,1],shaft_Nm=y[0,...,2],
        parameters=np.concatenate([a["p"],par],1)[0],states=states,weights=w[0],gate=g[0],
        profiles=ix[0],activation=z["hist"][0,:,:,:6],sensitivity=z["action"][0,:,:,:6],
        cost_mrad=c[0],world_cost_mrad=wc[0],mean_delta_mrad=feat[0,:,2],spread_mrad=feat[0,:,3],
        peak_abs_iq_A=np.abs(y[0,...,1]).max(-1),peak_abs_shaft_Nm=np.abs(y[0,...,2]).max(-1),
        base=int(base[0]),point=int(point[0]),threshold=float(cuts[vi]),normalized_gap=float(r[0]))
    # Same weighted trajectory, different decision rule. Apply the same causal
    # readout to each projected world before computing its tracking cost.
    projected=origin[:,None,:,:,0]+g[:,None]*(paths[...,0]-origin[:,None,:,:,0])
    np.testing.assert_allclose(np.einsum("bw,bwkt->bkt",w,projected),y[...,0],atol=1.e-11)
    each=1000.*np.sqrt(np.mean((projected-sample["ref"][None,None,None])**2,-1))
    expected=np.einsum("bw,bwk->bk",w,each)[0]
    assert np.all(expected>=c[0]-1.e-8)
    out.update(expected_cost_mrad=expected,uncertainty_gap_mrad=expected-c[0],
               cost_choice=int(expected.argmin()),raw_cost_choice=int((w[0]@wc[0]).argmin()))
    if actor is not None:
        change,risk=score(actor,feat)
        risk[0,base[0]]=0.
        change[0,base[0]]=0.
        cand=[j for j in range(7) if j!=base[0]]
        alt=cand[int(risk[0,cand].argmin())]
        out.update(estimated_delta_mrad=change[0],downside_score=risk[0],
                   learned=alt if risk[0,alt]<=rules[vi] else int(base[0]))
    assert all(np.isfinite(t).all() for t in out.values())
    return out


def check(x,d,b):
    m=json.loads((RES/"p28_world.json").read_text())
    a=json.loads((RES/"p28_confirm.json").read_text())
    refs=[]
    for key in ("world","value","confirm","reduce"):
        path=RES/f"p28_{key}.npz"
        assert digest(path)==json.loads(path.with_suffix(".json").read_text())["sha"]
        with np.load(path,allow_pickle=False) as z:refs.append(z["picks"])
    n=0;checks=0
    for mode in ("pairvote","joint","stage"):
        for j,s in enumerate(SEEDS):
            args=models(b,mode,s)
            for phase,panels in (("new",m["panels"]),("confirm",a["panels"])):
                if mode=="stage" and phase=="confirm":continue
                for idx,panel in enumerate(panels):
                    name,view=panel.split("_")
                    # Deliberately include a changed decision, if one exists.
                    base=refs[1][idx,j,0] if phase=="new" else refs[2][idx,j,0]
                    alt=refs[1][idx,j,2] if phase=="new" else refs[2][idx,j,1]
                    different=np.flatnonzero(base!=alt)
                    cases=[0,int(different[0]) if len(different) else 17]
                    if phase=="confirm" and mode=="pairvote":
                        changed=np.flatnonzero(refs[3][idx,j,1]!=refs[3][idx,j,0])
                        assert len(changed)>0
                        cases.append(int(changed[0]))
                    for h in cases:
                        f=b/phase/name/view/"fresh"/f"batch_{h//256*32:04d}.npz"
                        assert digest(f)==json.loads(f.with_suffix(".json").read_text())["sha"]
                        with np.load(f,allow_pickle=False) as z:obs={k:z[k][h%256].copy() for k in KEYS}
                        y=predict(x,d,b,obs,*args)
                        if phase=="new":
                            assert y["base"]==refs[0][idx,j,m["methods"].index(mode),h]
                            if mode=="pairvote":assert y["learned"]==alt[h]
                        else:
                            joint=mode=="joint"
                            assert y["base"]==refs[2][idx,j,5 if joint else 0,h]
                            assert y["point"]==refs[2][idx,j,6 if joint else 1,h]
                            if not joint:
                                assert y["learned"]==refs[2][idx,j,4,h]
                                assert y["cost_choice"]==refs[3][idx,j,1,h]
                                assert y["raw_cost_choice"]==refs[3][idx,j,3,h]
                        n+=1
                        if h==0 and phase=="new":
                            obs["plan"][1,99:]+=.08
                            obs["plan"][2]+=.015;obs["ref"][:]=0.
                            o=predict(x,d,b,obs,*args)
                            for k in ("parameters","states","weights","activation"):
                                np.testing.assert_array_equal(y[k],o[k])
                            for k in ("iq_A","q_rad","shaft_Nm","gate","sensitivity"):
                                np.testing.assert_allclose(y[k][[0,1,3,4,5,6],:99],
                                    o[k][[0,1,3,4,5,6],:99],atol=1.e-7)
                            checks+=1
    print("PASS",n,"individual cases,",checks,"candidate prefix and history invariance tests")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("x","d","b"):p.add_argument(k,type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--input",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS,default=5101)
    p.add_argument("--mode",choices=("pairvote","joint","stage"),default="pairvote")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.check:check(a.x,a.d,a.b)
    else:
        if a.input is None or a.out is None:p.error("supply --input and --out")
        with np.load(a.input,allow_pickle=False) as f:sample={k:f[k] for k in f.files}
        y=predict(a.x,a.d,a.b,sample,*models(a.b,a.mode,a.seed))
        with a.out.open("xb") as f:np.savez_compressed(f,**y)
        print("offline",y["cost_mrad"],y["base"],y["point"],y.get("learned"),y["cost_choice"])
