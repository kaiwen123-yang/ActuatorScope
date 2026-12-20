"""P25 publication. Rebuild derived statistics with NumPy, without trajectory or weight access."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from p21_score import compare

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
OUT = ROOT/"results"
SEEDS = [5101,5102,5103]
AXES = ["delay","filter","speed","accel"]
METHODS = ["grid","full","quarter","mechanical","drive","gru","prior_only","truth6"]
METRICS = ["dq_mrad","angle_mrad","iq_A","shaft_Nm","regret_mrad","state_q_mrad","state_iq_A"]


def sha(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix==".npz" else raw.replace(b"\r\n",b"\n")).hexdigest()


def collect(folder):
    path = folder/"p25_state.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["sha"]==sha(path)
    orig = np.load(path,allow_pickle=False)["scores"]
    blocks = [np.load(folder/f"axis_{i}.npz",allow_pickle=False)["scores"] for i in SEEDS]
    axes = np.stack([b[:4] for b in blocks])
    privileged = blocks[0][4:]
    assert privileged.shape==(4,2048,8)
    file = OUT/"p25_replay.npz"
    assert not file.exists()
    np.savez_compressed(file,base=orig,axes=axes.astype("f"),privileged=privileged.astype("f"))
    meta["code"]["p25_axis.py"] = sha(TOOLS/"p25_axis.py")
    meta["sha"] = sha(file)
    meta["axes"] = AXES
    file.with_suffix(".json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")


def table(name,rows,write):
    path=OUT/("p25_"+name+".csv")
    if write:
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
        path.write_bytes(f.getvalue().encode())
    with path.open(encoding="utf8") as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==len(rows)
    for a,b in zip(saved,rows):
        assert a.keys()==b.keys()
        for k,v in b.items():
            if isinstance(v,(float,np.floating)):
                assert np.isclose(float(a[k]),v,rtol=2e-8,atol=1e-9),(k,v,a[k])
            else:
                assert str(v)==a[k]
    print("PASS",name,len(rows))


def main(write):
    f=OUT/"p25_replay.npz"
    meta=json.loads(f.with_suffix(".json").read_text())
    assert meta["sha"]==sha(f) and meta["hardware"] is False
    assert meta["methods"]==METHODS and meta["seeds"]==SEEDS and meta["axes"]==AXES
    assert meta["metrics"]==METRICS and len(meta["sources"])==8
    cfg=meta["setup"]
    assert cfg["seed"]==25122001 and cfg["parents"]==256 and cfg["steps"]==64
    for name,h in meta["code"].items():
        assert sha(TOOLS/name)==h
    a=np.load(f,allow_pickle=False)
    x=a["base"].astype(float)
    z=a["axes"].astype(float)
    t=a["privileged"].astype(float)
    assert x.shape==(3,8,2048,7) and z.shape==(3,4,2048,8) and t.shape==(4,2048,8)
    assert all(np.isfinite(j).all() and j.min()>=0 for j in (x,z,t))
    for i in (0,7):
        np.testing.assert_array_equal(x[0,i],x[1,i])
        np.testing.assert_array_equal(x[0,i],x[2,i])
    assert x[:,0,:,-2:].max()==0 and x[:,1,:,-2:].mean()>0
    metrics=dict(zip(METHODS,x.mean(0)))
    extra=z.mean(0)
    metrics.update({key:value[:,:7] for key,value in zip(AXES,extra)})
    metrics.update({"truth_"+key:value[:,:7] for key,value in zip(AXES,t)})
    moved={key:value[:,7] for key,value in zip(AXES,extra)}
    moved.update({"truth_"+key:value[:,7] for key,value in zip(AXES,t)})
    rows=[];pairs=[];seeds=[]
    for i,seed in enumerate(SEEDS):
        for j,name in enumerate(METHODS[:-1]+AXES):
            values=x[i,j] if j<7 else z[i,j-7,:,:7]
            seeds.append(dict(seed=seed,method=name,**dict(zip(METRICS,values.mean(0)))))
    for task in range(5):
        sel=np.arange(2048)//8%4==task-1 if task else np.ones(2048,bool)
        panel="T"+str(task) if task else "all"
        n=int(sel.sum()//8)
        for k,values in metrics.items():
            v=values[sel]
            base=metrics["grid"][sel]
            gap=(v[:,0]-base[:,0]).reshape(n,8).mean(1)
            rows.append(dict(panel=panel,model=k,parents=n,n=len(v),privileged=int(k.startswith("truth")),
                             **dict(zip(METRICS,v.mean(0))),angle95_mrad=np.quantile(v[:,1],.95),
                             worse_gt1=int((gap>1).sum()),better_gt1=int((gap< -1).sum()),
                             changed_fraction=moved[k][sel].mean() if k in moved else ""))
            if k=="grid": continue
            for ref in (["grid","drive","mechanical","gru","prior_only"] if k=="full" else ["grid"]):
                for j,m in enumerate(METRICS[:5]):
                    pairs.append(compare(panel,k,ref,m,v[:,j].reshape(n,8),
                                         metrics[ref][sel,j].reshape(n,8)))
    table("summary",rows,write)
    table("pairs",pairs,write)
    table("seeds",seeds,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--collect",type=Path)
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    if a.collect:
        collect(a.collect)
    main(a.write)
