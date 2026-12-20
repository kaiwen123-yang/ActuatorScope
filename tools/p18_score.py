"""Public single-motor comparison. No hardware input and no hidden plant state."""
import argparse
import hashlib
import json
import math
import numpy as np
from p17_score import contrast, risk, weights, OUT, ROOT, hash_file
from p18_axis import CASES, SEED, N
from p18_torque import METHODS,HORIZONS,METRICS,K


def table(name,rows,write):
    import csv,io
    path=OUT/f"p18_{name}.csv"
    if write:
        stream=io.StringIO()
        w=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:format(x,".10g") if isinstance(x,(float,np.floating)) else x
                        for k,x in row.items()})
        path.write_bytes(stream.getvalue().encode())
    with path.open(encoding="utf8",newline="") as file:
        saved=list(csv.DictReader(file))
    assert len(saved)==len(rows)
    for a,b in zip(rows,saved):
        assert a.keys()==b.keys()
        for k,x in a.items():
            if isinstance(x,(float,np.floating)):
                assert math.isclose(x,float(b[k]),rel_tol=1e-8,abs_tol=1e-8)
            else:
                assert str(x)==b[k]
    print("PASS",name,len(rows))


def paired(group,label,metric,x):
    c=contrast(x)
    a=x.reshape(-1,8).mean(1)
    lo,hi=np.quantile(np.einsum("ij,j->i",weights(N),a),[.0125,.9875])
    return dict(panel=group,contrast=label,metric=metric,lo975=lo,hi975=hi,**c)


def verify(path):
    cfg=json.loads(path.with_suffix(".json").read_text())
    assert hash_file(path)==cfg["sha"]
    return cfg


def axis(write):
    src=OUT/"p18_axis.npz"
    cfg=verify(src)
    assert not cfg["hardware"] and cfg["seed"]==SEED==18122001 and cfg["parents"]==N==128
    assert cfg["driver"]==hash_file(ROOT/"tools/p18_axis.py")
    assert cfg["search"]==hash_file(ROOT/"tools/deploy/p18_axis.cpp")
    assert cfg["conditions"]=={k:list(v) for k,v in CASES.items()}
    for k,v in cfg["base"]["sha"].items():
        assert hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==v
    rows,pairs,deltas=[],[],{}
    methods=METHODS+("grid_gate","halton_gate","min_residual","min_gate")
    with np.load(src,allow_pickle=False) as z:
        for panel,(unit,period,off) in CASES.items():
            np.testing.assert_array_equal(z["legacy_inputs"],z[panel+"_inputs"])
            np.testing.assert_array_equal(z[("outside" if off else "legacy")+"_plant"],z[panel+"_plant"])
            assert not np.any(z["legacy_plant"]==z["outside_plant"])
            y,loss,a,e,r,v=[z[panel+"_"+k] for k in ("cost","loss","action","effect","regret","valid")]
            assert y.shape==(1024,5) and loss.shape==(1024,3)
            assert a.shape==(1024,3,12) and a.max()<7
            assert all(np.isfinite(t).all() and t.min()>=0 for t in (loss,y,e,r))
            if period==4:
                assert (v==59).all()
            ii=np.arange(len(y))
            idx=np.where(loss[:,1:]<=.25*loss[:,:1],[1,2],0)
            np.testing.assert_array_equal(y[:,3:],y[ii[:,None],idx])
            # Secondary, post-hoc gate: choose a complete path from opening data alone.
            win=1+loss[:,1:].argmin(1)
            gate=np.where(loss[ii,win]<=.25*loss[:,0],win,0)
            ids=np.column_stack([np.tile(np.arange(3),(len(y),1)),idx,win,gate])
            full=y[ii[:,None],ids]
            np.testing.assert_array_equal(y,full[:,:5])
            for j,name in enumerate(methods):
                q=ids[:,j]
                cost=full[:,j]
                rows.append(dict(panel=panel,method=name,n=len(y),received=v.mean(),
                    grid=int((q==1).sum()),halton=int((q==2).sum()),rms=cost.mean(),
                    effect=e[ii,q].mean(),regret=r[ii,q].mean(),**risk(cost,y[:,0])))
                deltas[panel,name]=cost-y[:,0]
                if j:
                    pairs.append(paired(panel,name+"-gn4","cost",cost-y[:,0]))
            for j,k in [(2,1),(4,3),(5,1),(6,3)]:
                for metric,value in [("cost",y),("effect",e),("regret",r)]:
                    x=value[ii,ids[:,j]]-value[ii,ids[:,k]]
                    pairs.append(paired(panel,methods[j]+"-"+methods[k],metric,x))
        for p,q in [("direct","rotor"),("fine","rotor"),("slow","rotor"),("outside","rotor"),
                    ("coarse_out","outside"),("slow_out","outside")]:
            for name in methods[1:]:
                pairs.append(paired(p+"-"+q,name+"-gn4","interaction",deltas[p,name]-deltas[q,name]))
    table("control",rows,write)
    table("pairs",pairs,write)


def torque(write):
    path=OUT/"p18_torque.npz"
    info=verify(path)
    assert info["code"]==hash_file(ROOT/"tools/p18_torque.py")
    assert info["axis"]==hash_file(OUT/"p18_axis.npz")
    assert info["metrics"]==list(METRICS) and info["methods"]==list(METHODS)
    assert info["windows"]==list(HORIZONS) and info["K"]==K
    rows,pairs=[],[]
    with np.load(path,allow_pickle=False) as z:
        for panel in CASES:
            stats=z[panel]
            assert stats.shape==(1024,2,3,len(METRICS)) and np.isfinite(stats).all()
            np.testing.assert_allclose(stats[:,:,:,1],stats[:,:,:,0]*K,rtol=1e-12)
            for k,h in enumerate(HORIZONS):
                x=stats[:,k]
                for j,method in enumerate(METHODS):
                    rows.append(dict(panel=panel,horizon=h,method=method,n=len(x),
                        **dict(zip(METRICS,x[:,j].mean(0))),
                        shaft_p95_Nm=np.quantile(x[:,j,2],.95)))
                    for col,baseline in ((4,"driveproxy"),(5,"held")):
                        pairs.append(paired(panel,method+"-"+baseline,"shaft_"+str(h),
                                            x[:,j,2]-x[:,j,col]))
                for i,j in [(1,0),(2,0),(2,1)]:
                    for m in (0,2,3):
                        pairs.append(paired(panel,METHODS[i]+"-"+METHODS[j],METRICS[m]+"_"+str(h),
                                            x[:,i,m]-x[:,j,m]))
    table("torque",rows,write)
    table("torque_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--axis-only",action="store_true")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    axis(args.write)
    if not args.axis_only:
        torque(args.write)
