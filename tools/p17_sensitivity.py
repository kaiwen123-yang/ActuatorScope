"""Post-hoc robustness diagnostics. Never used to replace the fixed 10k comparison."""
import argparse
import numpy as np
from p17_score import OUT,put


def tail(count,y):
    remainder=np.full(len(count),41)
    total=np.zeros(len(count))
    for i in np.argsort(-y):
        take=np.minimum(count[:,i//8],remainder)
        total+=take*y[i]
        remainder-=take
        if remainder.max()==0:
            break
    return total/41


def audit(write):
    rows=[]
    with np.load(OUT/"p17_repeat.npz",allow_pickle=False) as f:
        for panel in ("normal","shift"):
            y=f[panel+"_cost"]
            d=y[:,2]-y[:,0]
            boot=[]
            for seed in range(111217,111227):
                rng=np.random.default_rng(seed)
                indices=rng.integers(128,size=(10000,4,128))*4+np.arange(4)[None,:,None]
                count=np.zeros((10000,512),dtype=np.int16)
                np.add.at(count,(np.arange(10000)[:,None],indices.reshape(10000,512)),1)
                boot.append(tail(count,y[:,2])-tail(count,y[:,0]))
            hi=np.quantile(boot,.9875,axis=1)
            lower,upper=np.quantile(boot,[.0125,.9875])
            parents=d.reshape(-1,8).mean(1)
            rows.append(dict(panel=panel,median_episode=np.median(d),median_parent=np.median(parents),
                improved5=int((d < -5).sum()),harmed5=int((d>5).sum()),improved10=int((d < -10).sum()),
                harmed10=int((d>10).sum()),mean_clipped5=np.clip(d,-5,5).mean(),
                mean_clipped10=np.clip(d,-10,10).mean(),best=d.min(),worst=d.max(),
                top5_benefit_share=np.sort(d)[:5].sum()/d[d<0].sum(),lo100k=lower,hi100k=upper,
                min_hi10k=hi.min(),max_hi10k=hi.max()))
    put("sensitivity",rows,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    audit(cli.parse_args().write)
