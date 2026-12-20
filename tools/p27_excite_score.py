"""Validate mechanism-specific excitation scores. One parent is the entire paired group."""
from pathlib import Path
import numpy as np
import argparse,json
from p21_score import compare
from p26_score import ROOT,RES,sha
from p27_cross_score import put


def main(write):
    path=RES/"p27_excite.npz"
    m=json.loads(path.with_suffix(".json").read_text())
    assert m["sha"]==sha(path) and m["code"]==sha(ROOT/"tools/p27_recognize.py")
    design=m["design"]
    assert design["recipe"]==sha(ROOT/"tools/p27_excitation.py")
    assert design["train"]==19122001 and design["test"]==27122102 and design["step"]==64
    assert len(set(f["sha"] for f in m["models"]))==36 and all(f["loss"][-1][0]==768 for f in m["models"])
    assert not m["hardware"]
    z=np.load(path,allow_pickle=False)
    x=z["performance"].astype(float);v=z["means"];flags=z["active"].astype(float)
    assert x.shape==(4,3,1024,16) and v.shape==(4,3,3,16) and flags.shape==(1024,4,2)
    np.testing.assert_allclose(x.mean(2),v.mean(2),atol=1.e-7,rtol=2.e-6)
    assert x.min()>=-1e-7 and np.isfinite(x).all()
    rows=[];pairs=[];seeds=[];strata=[]
    for i,w in enumerate(design["probes"]):
        act=flags[:,i]>0.
        for j,k in enumerate(m["modes"]):
            a=x[i,j]
            vals=dict(zip(m["scores"],a.mean(0)))
            rows.append(dict(probe=w,mode=k,parents=256,n=1024,
                     command_rms_rad=z["amp"][:,i].mean(),travel_rad=z["travel"][:,i].mean(),
                     v_duty=flags[:,i,0].mean(),a_duty=flags[:,i,1].mean(),
                     any_v=int(act[:,0].sum()),any_a=int(act[:,1].sum()),**vals))
            for l,s in enumerate(m["seeds"]):
                seeds.append(dict(probe=w,mode=k,seed=s,**dict(zip(m["scores"],v[i,j,l]))))
            refs=[]
            if i:refs.append((0,j))
            if j in (0,2):refs.append((i,1))
            for u,b in refs:
                for f,name in enumerate(m["scores"]):
                    pairs.append(compare(w,k,design["probes"][u]+"_"+m["modes"][b],name,
                                   a[:,f].reshape(256,4),x[u,b,:,f].reshape(256,4)))
            for l in range(4):
                good=act[:,0].astype(int)+2*act[:,1].astype(int)==l
                if good.any():
                    strata.append(dict(probe=w,mode=k,activation=("none","v","a","va")[l],
                               parents=len(np.unique(np.nonzero(good)[0]//4)),n=int(good.sum()),
                               **dict(zip(m["scores"],a[good].mean(0)))))
    for k,values in (("excitation",rows),("excitation_pairs",pairs),("excitation_seeds",seeds),("excitation_active",strata)):
        put(k,values,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--write",action="store_true")
    main(cli.parse_args().write)
