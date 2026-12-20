"""Public paired and in-sample checks for post-hoc P24 four-world fits."""
import argparse
import json
import numpy as np
from p21_score import check_code,compare,sha
from p24_score import table,VIEWS,OUT,SEEDS

KINDS = ("weight","history","menu")


def main(write):
    path = OUT/"p24_worlds.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["sha"]==sha(path) and meta["seeds"]==list(SEEDS)
    assert (meta["cal"],meta["test"],meta["steps"],meta["hardware"])==(22122001,24122001,160,False)
    check_code("p24_worlds.py",meta["code"])
    earlier = json.loads((OUT/"p24_stats.json").read_text())
    assert meta["sources"]=={k:v[0] for k,v in earlier["sources"].items()}
    rows,comparisons,traces = [],[],[]
    with np.load(path,allow_pickle=False) as z, np.load(OUT/"p24_stats.npz",allow_pickle=False) as prev:
        assert z["names"].tolist()==[f"{k}_{s}" for k in KINDS for s in SEEDS]+["grid","flat","squared"]
        for v in VIEWS:
            a = z[v].astype(float)
            assert a.shape==(12,2048,4) and np.isfinite(a).all() and a.min()>=0
            np.testing.assert_allclose(a[9,:,:2],prev[v][0,:,:2],atol=.00015,rtol=1.e-5)
            assert (a[:,:,-1]<=1.).all() and (a[9,:,-1]==0.).all()
            methods = dict(zip(("grid","flat","squared"),a[9:]))
            for i,k in enumerate(KINDS):
                methods[k] = a[i*3:i*3+3].mean(0)
                for j,s in enumerate(SEEDS):
                    fit = meta["train_rms"][v][f"{k}_{s}"]
                    traces.append(dict(view=v,model=k,seed=s,parameters=meta["params"][k],
                                       **dict(zip(("start","step20","step80","step160"),fit)),
                                       new_dq_mrad=a[i*3+j,:,0].mean()))
            for t in range(5):
                ix = np.arange(2048)//8%4==t-1 if t else np.ones(2048,bool)
                panel = v+("_T"+str(t) if t else "")
                n = int(ix.sum()//8)
                for k,x0 in methods.items():
                    x = x0[ix]
                    change = (x[:,0]-methods["grid"][ix,0]).reshape(n,8).mean(1)
                    rows.append(dict(panel=panel,model=k,parents=n,dq_mrad=x[:,0].mean(),q_mrad=x[:,1].mean(),
                                     regret_mrad=x[:,2].mean(),q95_mrad=np.quantile(x[:,1],.95),
                                     tv=x[:,3].mean(),worse_gt1=int((change>1).sum()),
                                     better_gt1=int((change< -1).sum())))
                    refs = ["grid"] if k!="grid" else []
                    if k=="menu":
                        refs+=["history","weight"]
                    for ref in refs:
                        for j,m in enumerate(("dq_mrad","q_mrad","regret_mrad")):
                            comparisons.append(compare(panel,k,ref,m,x[:,j].reshape(n,8),
                                                      methods[ref][ix,j].reshape(n,8)))
    for key,data in (("worlds_summary",rows),("worlds_pairs",comparisons),("worlds_train",traces)):
        table(OUT,key,data,write)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    main(cli.parse_args().write)
