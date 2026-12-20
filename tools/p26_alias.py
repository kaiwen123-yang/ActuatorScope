"""Post-hoc diagnostic: same command history, one changed drive coordinate, identical received information?"""
import argparse,json
import numpy as np
from pathlib import Path
from p26_score import table
from p19_bench import digest

NAMES=["delay","filter","speed","accel"]


def collect(root):
    result=[]
    for location,seed in [(".",26122001),("repeat/dense",26122002),("repeat/coarse",26122002),("idset",26122003)]:
        folder=root/location/"fresh"
        tag="coarse" if location=="repeat/coarse" else "dense"
        for j in range(0,256,32):
            f=folder/f"batch_{j:04d}.npz"
            g=folder/f"labels_{j:04d}.npz"
            m=json.loads(f.with_suffix(".json").read_text())
            assert m["cfg"]["seed"]==seed and m["sha"]==digest(f) and m["target"]==digest(g)
            with np.load(f,allow_pickle=False) as x,np.load(g,allow_pickle=False) as y:
                np.testing.assert_array_equal(y["key"],[[seed,p,h,c] for p in range(j,j+32)
                                                         for h in range(2) for c in range(4)])
                left=np.arange(0,256,4)
                right=left+3
                for name in ("plan","ref","gain"):
                    np.testing.assert_array_equal(x[name][left],x[name][right])
                h=x["rx"][left];other=x["rx"][right]
                np.testing.assert_array_equal(h[:,:,[0,3,4,6,7]],other[:,:,[0,3,4,6,7]])
                eq=(h==other).all((1,2))
                mask=h[:,:,4]==0
                pos=(h[:,:,1]!=other[:,:,1])&mask
                iq=(h[:,:,5]!=other[:,:,5])&mask
                np.testing.assert_array_equal(eq,~(pos|iq).any(1))
                v=y["theta"][left,2:]!=y["theta"][right,2:]
                assert (v.sum(1)==1).all()
                coord=v.argmax(1)
                target=y["y"][...,0].astype(float)
                d=target[:,1:]-target[:,:1]
                delta=np.sqrt(np.mean((d[left]-d[right])**2,axis=(1,2)))*1000
                cost=y["score"]
                regret=cost-cost.min(1,keepdims=True)
                common=((regret[left]+regret[right])*.5).min(1)
                for k in range(64):
                    result.append(dict(seed=seed,view=tag,parent=j+k//2,preload=k%2,axis=NAMES[coord[k]],
                               same=int(eq[k]),q_diff=int(pos[k].sum()),iq_diff=int(iq[k].sum()),
                               n=int(mask[k].sum()),effect_mrad=delta[k],common_regret_mrad=common[k]))
    return result


def aggregate(recs):
    rows=[]
    assert len(recs)==2048
    for seed,view in ((26122001,"dense"),(26122002,"dense"),(26122002,"coarse"),(26122003,"dense")):
        for label in ["all",*NAMES]:
            a=[r for r in recs if int(r["seed"])==seed and r["view"]==view and (label=="all" or r["axis"]==label)]
            eq=np.array([int(r["same"]) for r in a],bool)
            x=np.array([float(r["effect_mrad"]) for r in a])
            g=np.array([float(r["common_regret_mrad"]) for r in a])
            q=np.array([int(r["q_diff"]) for r in a]);i=np.array([int(r["iq_diff"]) for r in a])
            assert len(a)==(512 if label=="all" else 128)
            rows.append(dict(seed=seed,view=view,axis=label,pairs=len(a),parents=len({r["parent"] for r in a}),
                    same=int(eq.sum()),same_parents=len({r["parent"] for r,f in zip(a,eq) if f}),
                    q_same=int((q==0).sum()),iq_same=int((i==0).sum()),
                    same_but_gt1=int((eq&(x>1.)).sum()),same_but_gt5=int((eq&(x>5.)).sum()),
                    conditional_floor_mrad=x[eq].mean()/2 if eq.any() else "",
                    all_pair_floor_mrad=(x*eq).mean()/2,
                    same_rank_conflicts=int((eq&(g>1e-6)).sum()),
                    same_regret_gt1=int((eq&(g>1.)).sum()),max_same_effect_mrad=x[eq].max() if eq.any() else "",
                    max_same_regret_mrad=g[eq].max() if eq.any() else ""))
    return rows


if __name__=="__main__":
    from p26_score import RES
    import csv
    p=argparse.ArgumentParser()
    p.add_argument("--collect",type=Path);p.add_argument("--write",action="store_true")
    a=p.parse_args()
    if a.collect:table("alias_rows",collect(a.collect),a.write)
    with (RES/"p26_alias_rows.csv").open(encoding="utf8") as f:
        table("alias",aggregate(list(csv.DictReader(f))),a.write)
