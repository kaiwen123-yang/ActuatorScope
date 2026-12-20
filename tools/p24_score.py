"""Verify public P24 summaries and the all-important unattainable oracle ceilings."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from p21_score import sha, compare, check_code

OUT = Path(__file__).resolve().parents[1]/"results"
VIEWS = ["rotor","hz50","coarse50"]
NETWORKS = ["full","gru","prior_only","no_filter"]
SEEDS = (5101,5102,5103)
NAMES = ["grid",*NETWORKS,"constant","context","tail","fir_global","fir_context","fir_tail"]
MEASURES = ["dq_mrad","q_mrad","regret_mrad","gain"]
ORACLE = ["best_segment","best_vertex","best_hull","no_step","full_step","norm","gain"]


def table(out,name,rows,write):
    path = out/("p24_"+name+".csv")
    if write:
        stream = io.StringIO()
        wr = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        for row in rows:
            wr.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
        path.write_bytes(stream.getvalue().encode())
    with path.open(encoding="utf8") as f:
        prev = list(csv.DictReader(f))
    assert len(prev)==len(rows)
    for a,b in zip(rows,prev):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):
                np.testing.assert_allclose(v,float(b[k]),rtol=2e-8,atol=1e-8)
            else:
                assert str(v)==b[k],(k,v,b[k])
    print("PASS",name,len(rows))


def main(out,write):
    stats = out/"p24_stats.npz"
    meta = json.loads(stats.with_suffix(".json").read_text())
    assert (meta["cal"],meta["new"],meta["nparents"],meta["hardware"])==(22122001,24122001,256,False)
    assert meta["folds"]==VIEWS and meta["sha"]==sha(stats)
    assert meta["fits"]==sha(out/"p24_fit.json")
    models = json.loads((OUT/"p22_stats.json").read_text())["runs"]
    hashes = {r["label"]:r["sha"] for r in models}
    assert meta["models"]=={f"{n}_{s}":hashes[f"{n}_{s}"] for n in NETWORKS for s in SEEDS}
    for name,h in meta["code"].items():
        check_code(name,h)
    assert set(meta["sources"])=={f"{s}_{i:04}.npz" for s in (22122001,24122001) for i in range(0,256,32)}
    assert len(set(h for pair in meta["sources"].values() for h in pair))==32
    rows,pairs,limits,reps = [],[],[],[]
    with np.load(stats,allow_pickle=False) as f:
        assert f["names"].tolist()==NAMES and f["metrics"].tolist()==MEASURES
        assert f["oracle_names"].tolist()==ORACLE
        for v in VIEWS:
            a = f[v].astype(float)
            head = f[v+"_oracle"].astype(float)
            raw = f[v+"_seed"].astype(float)
            assert a.shape==(11,2048,4) and head.shape==(2048,7) and raw.shape==(7,3,2048)
            assert all(np.isfinite(m).all() and m.min()>=0 for m in (a,head,raw))
            np.testing.assert_allclose(raw.mean(1),a[1:8,:,0],rtol=2e-6,atol=2e-6)
            assert (head[:,0]<=a[[0,1,5,6,7],:,0].min(0)+.001).all()
            assert (head[:,2]<=np.minimum(head[:,1],a[0,:,0])+.001).all()
            assert (head[:,3]+head[:,4]<=1.000001).all() and head[:,6].max()<=1.
            assert a[5:8,:,3].max()<=1.
            for j,n in enumerate(NAMES[1:8]):
                for k,s in enumerate(SEEDS):
                    reps.append(dict(view=v,model=n,seed=s,dq_mrad=raw[j,k].mean()))
            for task in range(5):
                mask = np.ones(2048,bool) if task==0 else np.arange(2048)//8%4 == task-1
                n = int(mask.sum()//8)
                group = v if task==0 else v+"_T"+str(task)
                x = {k:t[mask] for k,t in zip(NAMES,a)}
                base = x["grid"]
                for k,val in x.items():
                    d = (val[:,0]-base[:,0]).reshape(n,8).mean(1)
                    rows.append(dict(panel=group,model=k,parents=n,n=len(val),
                        **dict(zip(MEASURES,val.mean(0))),q95_mrad=np.quantile(val[:,1],.95),
                        dq95_mrad=np.quantile(val[:,0],.95),worse_gt1=int((d>1).sum()),
                        better_gt1=int((d< -1).sum()),worst_parent_mrad=d.max()))
                    for m,j in enumerate(MEASURES[:3]):
                        refs = ["grid"] if k!="grid" else []
                        if k=="tail":
                            refs += ["constant","context","full","gru","prior_only","no_filter"]
                        if k=="fir_tail":
                            refs += ["fir_context","fir_global","tail"]
                        for ref in refs:
                            pairs.append(compare(group,k,ref,j,val[:,m].reshape(n,8),x[ref][:,m].reshape(n,8)))
                p = head[mask]
                for j,label in enumerate(ORACLE[:3]):
                    m = compare(group,label,"grid","dq_mrad",p[:,j].reshape(n,8),base[:,0].reshape(n,8))
                    limits.append(dict(**m,oracle_mrad=p[:,j].mean(),base_mrad=base[:,0].mean(),
                                 no_step=p[:,3].mean(),full_step=p[:,4].mean(),
                                 correction_norm_mrad=p[:,5].mean(),mean_alpha=p[:,6].mean()))
    for name,values in (("summary",rows),("pairs",pairs),("oracle",limits),("seeds",reps)):
        table(out,name,values,write)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    main(a.out,a.write)
