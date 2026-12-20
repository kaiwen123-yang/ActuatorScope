"""Rebuild the frozen joint replay comparisons from public per-segment statistics."""
import argparse,csv,hashlib,io,json
from pathlib import Path
import numpy as np
from p21_score import compare, check_code

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/"results"


def sha(p):
    f=p.read_bytes()
    return hashlib.sha256(f if p.suffix not in (".py",".cpp",".csv",".json",".md") else f.replace(b"\r\n",b"\n")).hexdigest()


def table(name,rows,write,out=RES):
    path=out/("p26_"+name+".csv")
    if write:
        stream=io.StringIO()
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
        path.write_bytes(stream.getvalue().encode())
    with path.open(encoding="utf8") as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==len(rows)
    for r,s in zip(rows,saved):
        assert r.keys()==s.keys()
        for k,v in r.items():
            if isinstance(v,(float,np.floating)):
                assert abs(float(s[k])-v)<=1e-8*(1.+abs(v)),(k,v,s[k])
            else:assert str(v)==s[k]
    print("PASS",name,len(rows))


def validate():
    training=json.loads((RES/"p26_training.json").read_text())
    assert training["train"]==19122001 and training["parents"]==1024 and not training["physical_device"]
    assert len(training["models"])==len(set(r["sha"] for r in training["models"]))==18
    for k,h in training["code"].items():
        if (ROOT/"tools"/k).exists():
            assert sha(ROOT/"tools"/k)==h,k
        else:
            check_code(k,h)
    for r in training["models"]:
        assert r["history"][-1][0]==256 and len(r["history"])==8
    assert len(set(m["order"] for m in training["models"]))==3
    assert len(set(m["inputs"] for m in training["models"]))==1
    return training


def main(write):
    train=validate()
    f=RES/"p26_stats.npz"
    meta=json.loads(f.with_suffix(".json").read_text())
    assert meta["sha"]==sha(f) and meta["fits"]==sha(RES/"p26_training.json")
    assert meta["code"]==sha(ROOT/"tools/p26_eval.py")
    assert meta["seed"]==train["eval_root"]==26122001 and not meta["hardware"]
    assert meta["seeds"]==[5101,5102,5103] and len(set(meta["inputs"]))==8
    with np.load(f,allow_pickle=False) as z:
        x=z["metrics"].astype(float);p=z["picks"];d=z["interaction"].astype(float)
    assert x.shape==(3,16,2048,14) and p.shape==(3,16,2048) and d.shape==(3,16,256,2)
    assert np.isfinite(x).all() and x[...,:13].min()>=0 and p.max()<7
    for a in x,p,d:
        for j in [1,2]:np.testing.assert_array_equal(a[0,:4],a[j,:4])
    # For a fixed simulated future, regret plus gain over anchor must be invariant.
    gain=x[...,4]+x[...,13]
    np.testing.assert_allclose(gain,np.broadcast_to(gain[0,0],gain.shape),atol=2e-5,rtol=2e-6)
    methods=meta["labels"]
    rows=[];pairs=[];seeds=[];version=[]
    for j,k in enumerate(methods):
        for i,s in enumerate(meta["seeds"]):
            seeds.append(dict(model=k,seed=s,dq_mrad=x[i,j,:,0].mean(),regret_mrad=x[i,j,:,4].mean(),
                              interaction=d[i,j].mean()))
        for v,name in enumerate(["grid","near","wide","one"]):
            version.append(dict(model=k,drive=name,parents=256,n=512,
                                **dict(zip(meta["metrics"],x[:,j,v::4].mean((0,1))))))
    x=x.mean(0);d=d.mean(0)
    for j in range(5):
        keep=np.ones(256,bool) if j==0 else np.arange(256)%4==j-1
        n=int(keep.sum())
        sel=keep.repeat(8);panel="all" if j==0 else "T"+str(j)
        for i,k in enumerate(methods):
            y=x[i,sel]
            gap=(y[:,0]-x[0,sel,0]).reshape(n,8).mean(1)
            hurt=(y[:,13]<-1.).reshape(n,8).any(1)
            rows.append(dict(panel=panel,model=k,parents=n,n=n*8,**dict(zip(meta["metrics"],y.mean(0))),
                         q95_mrad=np.quantile(y[:,1],.95),interaction_mrad=d[i,keep].mean(),
                         worse_gt1=int((gap>1).sum()),better_gt1=int((gap< -1).sum()),
                         max_excess_mrad=gap.max(),anchor_harmed_gt1=int(hurt.sum()),
                         switch_rate=(p[:,i,:][:,sel]!=0).mean()))
            refs=["grid"] if k!="grid" else []
            if k in ("guided","bounded"):
                refs+=["physical8","plain","gru","vote","absolute"]
                refs+=["weight_only","state_only","future_only"] if k=="guided" else [
                       "guided","bounded_state","bounded_weight","bounded_future"]
            for ref in refs:
                z=methods.index(ref)
                for k0 in (range(13) if j==0 else (0,4)):
                    if k0==12:continue
                    pairs.append(compare(panel,k,ref,meta["metrics"][k0],
                                 y[:,k0].reshape(n,8),x[z,sel,k0].reshape(n,8)))
                pairs.append(compare(panel,k,ref,"interaction",d[i,keep],d[z,keep]))
    for key,value in (("summary",rows),("pairs",pairs),("versions",version),("seeds",seeds)):
        table(key,value,write)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    main(p.parse_args().write)
