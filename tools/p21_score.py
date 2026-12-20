"""Recreate P21 statistics with only Python and NumPy. No simulator, GPU or raw trajectories."""
import argparse
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
LEVELS=("L1","L2","L3b","L4a")
MECH=("inertia","friction","delay","filter","speed","accel")
SEEDS=(5101,5102,5103)
SMALL=("guided","plain","shift","no_bias","no_gate","unprojected","matched","gru")
BASE=("guided","matched","plain","gru")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_code(name,expected):
    path=next((path for path in (ROOT/"tools"/name,ROOT/"tools/fork"/name,ROOT/"tools/deploy"/name)
               if path.exists()),None)
    assert path and hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected,name


def table(name,rows,write):
    f=OUT/f"p21_{name}.csv"
    if write:
        data=io.StringIO()
        w=csv.DictWriter(data,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
        f.write_bytes(data.getvalue().encode())
    with f.open(encoding="utf8",newline="") as stream:
        prev=list(csv.DictReader(stream))
    assert len(prev)==len(rows)
    for a,b in zip(rows,prev):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):
                assert math.isclose(float(b[k]),v,rel_tol=2e-8,abs_tol=2e-8),(name,k,b[k],v)
            else:
                assert b[k]==str(v)
    print("PASS",name,len(rows))


@lru_cache(None)
def weights(n):
    rng=np.random.default_rng(111217)
    if n==256:
        ix=(rng.integers(64,size=(10000,4,64))*4+np.arange(4)[None,:,None]).reshape(10000,n)
    else:
        assert n==64
        ix=rng.integers(n,size=(10000,n))
    z=np.zeros((10000,n),dtype=np.int16)
    np.add.at(z,(np.arange(10000)[:,None],ix),1)
    if n==256:
        assert (z.reshape(10000,64,4).sum(1)==64).all()
    return z.astype(float)/n


def compare(group,a,b,metric,x,y):
    parent=(x-y).reshape(x.shape[0],-1).mean(1)
    probs=np.einsum("ij,j->i",weights(len(parent)),parent)
    lo,hi=np.quantile(probs,[.025,.975])
    lo4,hi4=np.quantile(probs,[.00625,.99375])
    leave=(parent.sum()-parent)/(len(parent)-1)
    return dict(panel=group,model=a,reference=b,metric=metric,parents=len(parent),
                difference=parent.mean(),lo=lo,hi=hi,lo4=lo4,hi4=hi4,
                improvement_pct=100*(y.mean()-x.mean())/max(y.mean(),1e-15),
                better=int((parent< -1e-9).sum()),worse=int((parent>1e-9).sum()),
                leave_min=leave.min(),leave_max=leave.max())


def validate(values,picks,actual):
    assert values.shape==(len(picks),8192,14) and picks.shape==(len(values),8192)
    assert np.isfinite(values).all() and values.min()>=0 and picks.max()<7 and picks.min()>=0
    used=actual[np.arange(8192)[None],picks]
    np.testing.assert_allclose(used,values[:,:,6],rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(used-actual.min(1),values[:,:,7],rtol=1e-6,atol=1e-7)


def groups():
    yield "all",np.ones(8192,bool)
    ix=np.arange(8192)
    for k,label in enumerate(LEVELS):
        yield label,(ix%4)==k
    for k,drive in enumerate(("grid_input","near","wide","one")):
        yield drive,(ix//4%4)==k
    for k in range(4):
        yield f"T{k+1}",(ix//32%4)==k


def process(names,values,pick,mode,actual,write):
    validate(values,pick,actual)
    mean={}
    seeds=[]
    for i,name in enumerate(names):
        key=name.rsplit("_",1)[0] if "_" in name else name
        mean.setdefault(key,[]).append(i)
        seeds.append(dict(model=name,dq_mrad=values[i,:,3].mean(),q_mrad=values[i,:,0].mean(),
                     i_A=values[i,:,1].mean(),tau_Nm=values[i,:,2].mean(),regret=values[i,:,7].mean()))
    avg={}
    for key,idx in mean.items():
        assert len(idx)==(1 if key in ("grid","uniform","single") else 3)
        avg[key]=values[idx].mean(0)
    summary=[];pairs=[]
    for panel,use in groups():
        n=64 if panel.startswith("T") else 256
        for key,z in avg.items():
            view=z[use]
            fr=use & (np.arange(8192)%4!=0)
            summary.append(dict(panel=panel,model=key,parents=n,segments=len(view),
                dq_mrad=view[:,3].mean(),q_mrad=view[:,0].mean(),q_p95=np.quantile(view[:,0],.95),
                i_A=view[:,1].mean(),tau_Nm=view[:,2].mean(),di_A=view[:,4].mean(),
                dtau_Nm=view[:,5].mean(),regret=view[:,7].mean(),chosen=view[:,6].mean(),
                regret_gt1=int((view[:,7]>1).sum()),regret_p95=np.quantile(view[:,7],.95),
                **{name:(float(z[fr,8+j].mean()) if fr.any() else "NA") if j==1 else view[:,8+j].mean()
                   for j,name in enumerate(MECH)}))
        for size in (("small","base") if mode=="main" else ("small",)):
            a=size+"_guided"
            for b in [key for key in avg if (key.startswith(size+"_") and key!=a) or key=="grid"]:
                for col,metric in ((3,"dq_mrad"),(0,"q_mrad"),(1,"i_A"),(2,"tau_Nm"),(7,"regret")):
                    if panel not in ("all",*LEVELS) and col!=3:
                        continue
                    pairs.append(compare(panel,a,b,metric,avg[a][use,col].reshape(n,-1),
                                         avg[b][use,col].reshape(n,-1)))
    table(mode+"_summary",summary,write)
    table(mode+"_pairs",pairs,write)
    table(mode+"_seeds",seeds,write)


def score(write,main_only):
    path=OUT/"p21_stats.npz"
    info=json.loads((OUT/"p21_receipt.json").read_text())
    assert sha(path)==info["sha"] and not info["cfg"]["hardware"]
    assert info["cfg"]["train"]==19122001 and info["cfg"]["dev"]==19122002
    for k,v in {**info["cfg"]["software"],**info["cfg"]["history"]}.items():
        check_code(k,v)
    check_code("p21_eval.py",info["evaluator"])
    expected=[f"{s}_{k}_{i}" for s,ks in (("small",SMALL),("base",BASE)) for k in ks for i in SEEDS]
    assert [x["name"] for x in info["runs"]]==expected
    assert len(set(x["sha"] for x in info["runs"]))==36
    assert len(set(x["order"] for x in info["runs"]))==3
    assert all(x["steps"]==2048 and x["history"][-1][0]==2048 for x in info["runs"])
    with np.load(path,allow_pickle=False) as f:
        names=f["names"].tolist()
        values=f["values"].astype(float)
        choices=f["pick"]
        diag=f["routing"]
        actual=f["actual"]
        energy=f["evidence"]
    assert names[:39]==["grid","single","uniform",*expected] and len(names)==63
    assert actual.shape==(8192,7) and energy.shape==(8192,6)
    validate(values,choices,actual)
    process(names[:39],values[:39],choices[:39],"main",actual,write)
    routing=[]
    for i,name in enumerate(names):
        routing.append(dict(model=name,weight_TV=diag[i,0],weight_entropy=diag[i,1],
            **{"gate_"+k:diag[i,2+j] for j,k in enumerate(MECH)},
            **{"peak_share_"+k:diag[i,8+j] for j,k in enumerate(MECH)}))
    table("routing",routing,write)
    ablate=[]
    for i in range(39,len(names)):
        orig,change=names[i].split("#")
        j=names.index(orig)
        for k,metric in ((3,"dq_mrad"),(0,"q_mrad"),(7,"regret")):
            ablate.append(dict(changed=int((choices[i]!=choices[j]).sum()),
                **compare("all",names[i],orig,metric,values[i,:,k].reshape(256,-1),
                          values[j,:,k].reshape(256,-1))))
    table("frozen_ablation",ablate,write)
    if main_only:
        return
    hold=OUT/"p21_hold.npz"
    r=json.loads(hold.with_suffix(".json").read_text())
    assert r["sha"]==sha(hold) and r["data"]==info["cfg"]["data"] and r["levels"]==list(LEVELS)
    check_code("p21_transfer.py",r["code"])
    held=[f"small_{kind}_{seed}" for kind in BASE for seed in SEEDS]
    assert [(w["held"],w["name"]) for w in r["weights"]]==[(s,n) for s in LEVELS for n in held]
    assert len(set(w["sha"] for w in r["weights"]))==48 and all(w["steps"]==1536 for w in r["weights"])
    assert len(set(w["order"] for w in r["weights"]))==12
    with np.load(hold,allow_pickle=False) as z:
        assert z["names"].tolist()==held
        process(["grid",*held],np.concatenate((values[:1],z["values"])),
                np.concatenate((choices[:1],z["pick"])),"hold",actual,write)
    print("PASS 36 mixed, 48 tier-exclusion fits; 147456 formal steps")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--main-only",action="store_true")
    args=parser.parse_args()
    score(args.write,args.main_only)
