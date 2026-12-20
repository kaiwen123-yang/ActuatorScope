"""Public P17 scoring. Only NumPy and stdlib, no simulator and no checkpoints."""
import argparse
import csv
import io
import json
import math
from functools import lru_cache
import hashlib
import numpy as np
from p17_drive import OUT, ROOT, METHODS, PANELS, hash_file
TEST = ("validation","nominal","inertia","friction","both")


def put(name, rows, write):
    path = OUT/f"p17_{name}.csv"
    if write:
        stream = io.StringIO()
        w = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v
                        for k,v in row.items()})
        path.write_bytes(stream.getvalue().encode())
    with path.open(encoding="utf8",newline="") as f:
        saved=list(csv.DictReader(f))
    assert len(saved)==len(rows)
    for x,y in zip(rows,saved):
        assert x.keys()==y.keys()
        for k,t in x.items():
            if isinstance(t,(float,np.floating)):
                assert math.isclose(t,float(y[k]),abs_tol=1e-8,rel_tol=1e-8),(name,k,t,y[k])
            else:
                assert str(t)==y[k],(name,k,t,y[k])
    print("PASS",name,len(rows))


@lru_cache(None)
def weights(n):
    assert n%4 == 0
    rng = np.random.default_rng(111217)
    j = rng.integers(n//4,size=(10000,4,n//4))*4 + np.arange(4)[None,:,None]
    counts = np.zeros((10000,n),np.int16)
    np.add.at(counts,(np.arange(10000)[:,None],j.reshape(10000,n)),1)
    assert np.all(counts.reshape(-1,n//4,4).sum(1)==n//4)
    return counts.astype(float)/n


def contrast(x):
    p = x.reshape(-1,8).mean(1)
    n = len(p)
    b = np.einsum("ij,j->i",weights(n),p)
    lo,hi = np.quantile(b,[.025,.975])
    low6,high6 = np.quantile(b,[.025/6,1-.025/6])
    leave = (p.sum()-p)/(n-1)
    return dict(parents=n,diff=p.mean(),lo=lo,hi=hi,lo6=low6,hi6=high6,
                better=int((p < -1e-9).sum()),worse=int((p > 1e-9).sum()),
                loo_min=leave.min(),loo_max=leave.max())


@lru_cache(None)
def upper(k,n):
    if k==n:
        return 1.
    left,right=0.,1.
    for _ in range(55):
        z=(left+right)/2
        cdf=sum(math.comb(n,i)*z**i*(1-z)**(n-i) for i in range(k+1))
        if cdf>.05:
            left=z
        else:
            right=z
    return right


def risk(y,base):
    d=y-base
    n=len(d)//8
    k=int((d.reshape(n,8)>1).any(1).sum())
    tail=math.ceil(len(y)*.01)
    return dict(harm=int((d>1).sum()),help=int((d < -1).sum()),affected=k,
                upper95=upper(k,n),max_extra=d.max(),tail_n=tail,
                worst_rms=np.sort(y)[-tail:].mean(),worst_extra=np.sort(d)[-tail:].mean(),
                benefit=np.maximum(-d,0).mean(),damage=np.maximum(d,0).mean())


def load(panel):
    path=OUT/f"p17_{panel}.npz"
    m=json.loads(path.with_suffix(".json").read_text())
    assert m["digest"]==hash_file(path) and m["panel"]==panel
    c=m["config"]
    assert c["methods"]==METHODS and c["panels"][panel]==list(PANELS[panel])
    assert not c["timed"] and not c["hardware"]
    for rel,sha in c["sha"].items():
        b=(ROOT/rel).read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha256(b).hexdigest()==sha,rel
    with np.load(path,allow_pickle=False) as f:
        z={k:f[k] for k in f.files}
    n=PANELS[panel][1]*8
    assert z["pairs"].shape==(n,7,12) and z["pairs"].max()<49
    assert z["hit"].shape==(n,7,4) and z["hit"].dtype==bool
    for k in ("cost","position","effect","regret"):
        assert z[k].shape==(n,7) and np.isfinite(z[k]).all() and z[k].min()>=0
        if k!="cost":
            np.testing.assert_array_equal(z[k][:,[0,4]],z[k][:,[1,5]])
    np.testing.assert_array_equal(z["pairs"][:,[0,4],0],z["pairs"][:,[1,5],0])
    assert len(set(z["inputs"]))==m["parts"]==n//64
    return z


def baseline(z,panel):
    names={}
    if panel=="p15":
        with np.load(OUT/"p15_replica_stats.npz",allow_pickle=False) as f:
            y,pairs=f["cost"],f["action"]
        cfg=json.loads((OUT/"p15_replica_receipt.json").read_text())["config"]
        names["signed"]=y[:,1]
        for j in range(2,20,3):
            name=cfg["methods"][j].rsplit("_",1)[0]
            assert [name+"_"+str(i) for i in (5101,5102,5103)]==cfg["methods"][j:j+3]
            names[name]=y[:,j:j+3].mean(1)
    else:
        y,pairs=[],[]
        for key in ("shadow","recheck"):
            with np.load(OUT/f"p16_{key}.npz",allow_pickle=False) as f:
                y.append(f["tracking"])
                pairs.append(f["acts"])
        y,pairs=np.concatenate(y),np.concatenate(pairs)
    np.testing.assert_array_equal(z["pairs"][:,0]//7,pairs[:,0])
    np.testing.assert_allclose(z["cost"][:,0],y[:,0],rtol=0,atol=1e-10)
    return names


def control(write,shift):
    rows,comparisons,by_task=[],[],[]
    panels=TEST[1:] if shift else ("p15","p16","validation")
    name="shift" if shift else "control"
    data={k:load(k) for k in panels}
    if shift:
        for k in panels:
            np.testing.assert_array_equal(data[k]["inputs"],data["nominal"]["inputs"])
    for panel,z in data.items():
        old=baseline(z,panel) if panel in ("p15","p16") else {}
        groups=[(panel,slice(None))] if panel!="p16" else [
            ("p16pilot",slice(0,256)),("p16repeat",slice(256,None))]
        for group,sl in groups:
            cost=z["cost"][sl]
            task=np.arange(len(cost))//8%4
            for i,m in enumerate(METHODS):
                y=cost[:,i]
                hit=z["hit"][sl,i]
                rows.append(dict(panel=group,method=m,n=len(y),rms=y.mean(),
                    position=z["position"][sl,i].mean(),effect=z["effect"][sl,i].mean(),
                    regret=z["regret"][sl,i].mean(),joint=hit.all(1).mean(),
                    **dict(zip(("lag","filter","speed","accel"),hit.mean(0))),
                    **risk(y,cost[:,0])))
                for j in range(4):
                    delta=(y-cost[:,0])[task==j]
                    by_task.append(dict(panel=group,method=m,task=j+1,
                                        **contrast(delta),harm=int((delta>1).sum())))
            def add(a,b,metric,delta):
                comparisons.append(dict(panel=group,a=a,b=b,metric=metric,**contrast(delta)))
            for k in ("cost","position","effect","regret"):
                u=z[k][sl]
                for j in range(1,7):
                    add(METHODS[j],"gn4",k,u[:,j]-u[:,0])
                for j in (1,2,3,5,6):
                    add("grid",METHODS[j],k,u[:,4]-u[:,j])
            for k,other in old.items():
                add("grid",k,"cost",cost[:,4]-other)
            if shift and panel!="nominal":
                v=data["nominal"]["cost"]
                add("grid-gn4","nominal_grid-gn4","interaction",cost[:,4]-cost[:,0]-v[:,4]+v[:,0])
    put(name,rows,write)
    put(name+"_pairs",comparisons,write)
    put(name+"_tasks",by_task,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--main-only",action="store_true")
    a=cli.parse_args()
    control(a.write,False)
    if not a.main_only:
        control(a.write,True)
