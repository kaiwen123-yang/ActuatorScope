"""Rebuild frozen P26 replacement audit. Meta-neural path effects must be read at fixed weights."""
from pathlib import Path
import argparse,json,csv
import numpy as np
from p21_score import compare
from p26_score import ROOT,RES,sha


def put(name,rows,write):
    file=RES/f"p27_{name}.csv"
    if write:
        with file.open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    with file.open(encoding="utf8",newline="") as f:
        existing=list(csv.DictReader(f))
    assert len(existing)==len(rows)
    for r,s in zip(rows,existing):
        assert r.keys()==s.keys()
        for k,v in r.items():
            if isinstance(v,(float,np.floating)):
                assert np.isfinite(v) and abs(float(s[k])-v)<1.e-8*(1.+abs(v)),(k,v,s[k])
            else:assert str(v)==s[k]
    print("PASS",name,len(rows))


def score(write):
    f=RES/"p27_cross.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert m["code"]==sha(ROOT/"tools/p27_cross.py") and m["sha"]==sha(f) and m["old"]
    z=np.load(f,allow_pickle=False)
    x=z["history"].astype(float);d=z["diag"]
    assert x.shape==(3,10,2048,5) and d.shape==(3,2048,14) and np.isfinite(d).all()
    assert m["arms"]==["vote","other_weights","other_path","joint","state","future","filter","speed","accel","half"]
    old=np.load(RES/"p26_repeat.npz",allow_pickle=False)["metrics"].astype(float)
    ids=np.load(RES/"p26_id.npz",allow_pickle=False)["x"].astype(float)
    summary=[];pairs=[];flags=[]
    for idx,panel in enumerate(("dense2","coarse2","dense3")):
        prior=old[:,idx,5:7,:,:5] if idx<2 else ids[:,2:4,:,:5]
        np.testing.assert_allclose(x[idx,[0,3]],prior.mean(0),atol=3.e-5,rtol=3.e-5)
        assert (d[idx,:,1]<=x[idx,[1,3],:,0].min(0)+1e-5).all()
        for group in range(5):
            mask=np.ones(2048,bool) if not group else np.arange(2048)//8%4==group-1
            n=int(mask.sum()/8)
            name=panel+("_T"+str(group) if group else "")
            v=x[idx][:,mask];a=d[idx,mask]
            orig,weights,path,final=v[:4]
            assert np.allclose((weights-orig)+(path-orig)+(final-weights-path+orig),final-orig)
            for j,arm in enumerate(m["arms"]):
                summary.append(dict(panel=name,arm=arm,parents=n,**dict(zip(m["fields"],v[j].mean(0)))))
            for term,y,ref in [("total",final,orig),("weights",weights,orig),("path",path,orig),
                    ("cross",final+orig,weights+path),("rewrite_given_joint_weights",final,weights),
                    ("state_only",v[4],weights),("future_only",v[5],weights),
                    ("state_x_future",final+weights,v[4]+v[5]),("filter",v[6],weights),
                    ("speed",v[7],weights),("accel",v[8],weights),("half",v[9],weights)]:
                for k in (range(5) if not group else [0]):
                    s=compare(name,term,"paired",m["fields"][k],y[:,k].reshape(n,8),ref[:,k].reshape(n,8))
                    # Ratios on algebraic contrasts have no physical interpretation.
                    for key in ("improvement_pct","reference","lo4","hi4"):s.pop(key)
                    pairs.append(s)
            flags.append(dict(panel=name,parents=n,**dict(zip(m["diagnostics"],a.mean(0))),
                         step_median=np.median(a[:,9]),linear_median=np.median(a[:,4]),
                         actual95=np.quantile(a[:,9],.95),tangent95=np.quantile(a[:,4],.95)))
    for k,rows in (("cross_summary",summary),("cross_effect",pairs),("cross_gradient",flags)):
        put(k,rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
