"""Recompute identification, decision and drive-profile comparisons from P26 ID metrics."""
import argparse,json
import numpy as np
from p26_score import validate,ROOT,RES,sha,table
from p21_score import compare


def main(write):
    validate()
    path=RES/"p26_id.npz"
    meta=json.loads(path.with_suffix(".json").read_text())
    assert meta["sha"]==sha(path) and meta["seed"]==26122003 and not meta["hardware"]
    assert len(set(meta["inputs"]))==8
    for k,h in meta["code"].items():assert sha(ROOT/"tools"/k)==h
    old=json.loads((RES/"p26_repeat.json").read_text())
    prior={r["sha"]for r in old["models"]}
    assert len(set(r["sha"] for r in meta["models"]))==12
    for r in meta["models"]:
        if r["model"] in ("joint","separate"):assert r["trace"][-1][0]==1024
        else:assert r["sha"] in prior
    with np.load(path,allow_pickle=False) as z:
        trajectory=z["x"].astype(float)
        posterior=z["ids"].astype(float)
    assert trajectory.shape==(3,10,2048,14) and posterior.shape==(3,5,2048,13)
    assert np.isfinite(trajectory).all() and np.isfinite(posterior).all()
    assert posterior.min()>=-1.e-6 and trajectory[:,:,:,:-1].min()>=0
    anchor=trajectory[...,4]+trajectory[...,13]
    np.testing.assert_allclose(anchor,np.broadcast_to(anchor[0,0],anchor.shape),atol=2.e-5,rtol=1.e-5)
    records=[];pairs=[];seeds=[]
    for title,a,names,fields in (("parameters",posterior,meta["post"],meta["estimates"]),
                                 ("forecast",trajectory,meta["methods"],meta["fields"])):
        assert names[0]=="grid"
        np.testing.assert_array_equal(a[0,0],a[1,0])
        np.testing.assert_array_equal(a[0,0],a[2,0])
        for j,k in enumerate(names):
            for s in range(3):
                seeds.append(dict(task=title,model=k,seed=5101+s,first_metric=fields[0],
                               value=a[s,j,:,0].mean(),second_metric=fields[8] if title=="parameters" else fields[4],
                               second_value=a[s,j,:,8 if title=="parameters" else 4].mean()))
        avg=a.mean(0)
        rows=[]
        for label,mask in [("all",np.ones(2048,bool))]+[(m,np.arange(2048)%4==i) for i,m in
                                    enumerate(("grid_drive","near","wide","one"))]:
            n=int(mask.sum())
            for j,k in enumerate(names):
                z=avg[j,mask]
                row=dict(panel=label,model=k,parents=256,n=n,**dict(zip(fields,z.mean(0))))
                if title=="forecast":
                    gap=(z[:,0]-avg[0,mask,0]).reshape(256,-1).mean(1)
                    row.update(q95_mrad=np.quantile(z[:,1],.95),worse_gt1=int((gap>1).sum()),
                               better_gt1=int((gap< -1).sum()),worst_gap=gap.max())
                rows.append(row)
                if not j:continue
                refs=["grid"]
                if k=="longjoint":refs+=["longvote"]
                if title=="parameters" and k in ("joint","separate"):
                    refs+=["longvote","longjoint"]
                    if k=="joint":refs+=["separate"]
                elif title=="forecast" and j>=4:
                    refs+=["longvote","longjoint"]
                    if k.startswith("joint_"):refs.append(k.replace("joint_","separate_"))
                which=range(len(fields)) if label=="all" else ([0,4,8] if title=="parameters" else [0,4])
                for ref in refs:
                    for v in which:
                        r=compare(label,k,ref,fields[v],z[:,v].reshape(256,-1),avg[names.index(ref),mask,v].reshape(256,-1))
                        pairs.append(dict(task=title,**r))
        table("id_"+title,rows,write)
    table("id_pairs",pairs,write)
    table("id_seeds",seeds,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    main(p.parse_args().write)
