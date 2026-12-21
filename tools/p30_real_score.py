"""Rebuild the uncalibrated and calibrated record-level evaluations."""
import argparse,json
from pathlib import Path
import numpy as np
from p26_score import ROOT,RES,sha
from p26_public_score import inputs
from p30_tables import put


def ratio(v,n):
    return v/n if n else ""


def public(source,write=False):
    m=json.loads((RES/"p30_public.json").read_text())
    assert m["code"]==sha(ROOT/"tools/p30_public.py") and m["sha"]==sha(RES/"p30_public.npz")
    assert m["parent"]==sha(RES/"p29_public.json")
    prev=json.loads((RES/"p29_public.json").read_text())
    assert prev["models"]==m["models"] and len(m["models"])==66 and m["seeds"]==[5101,5102,5103]
    assert prev["sha"]==sha(RES/"p29_public.npz")
    assert all(sha(source/k)==v for k,v in json.loads((RES/"p26_public_data.json").read_text())["sources"].items())
    names=m["methods"]
    assert names==["mean","expected","adjust_mean","adjust_expected","joint","same_alarm"]
    idx,lookup,clusters=inputs(source)
    v=np.load(RES/"p30_public.npz",allow_pickle=False)["metrics"]
    assert v.shape==(430,3,6,6) and np.isfinite(v).all() and v[...,0].min()>=0
    np.testing.assert_allclose(v[:,:,:2,0],np.load(RES/"p29_public.npz",allow_pickle=False)["value"][:,:,:2],
                               atol=1.e-7,rtol=2.e-6)
    assert (v[...,4:]==v[:,:1,:1,4:]).all()
    assert (v[...,2]<=v[...,4]).all() and (v[...,3]<=v[...,5]-v[...,4]).all()
    rows=[]
    for ds,split in sorted({k[:2] for k in idx}):
        ix=[i for i,k in enumerate(idx) if k[:2]==(ds,split)]
        group=np.array([clusters.get(idx[i],idx[i][2]) for i in ix])
        unit={"emps":"mm","ced":"sensor"}.get(ds,"mrad")
        a=v[ix];base=a[:,:,0,0];other=a[:,:,1,0]
        for j,n in enumerate(names):
            x=a[:,:,j];tot=x.sum((0,1));mae=x[:,:,0].mean()
            compare=x[:,:,0]-base
            skip=[compare[group!=k].mean() for k in set(group) if (group!=k).any()]
            rows.append(dict(dataset=ds,split=split,unit=unit,files=len(ix),groups=len(set(group)),method=n,
                axes_windows=int(tot[5]/3),high=int(tot[4]/3),mae=mae,bias=x[:,:,1].mean(),
                pct_vs_mean=100.*(mae/base.mean()-1),pct_vs_expected=100.*(mae/other.mean()-1),
                recall=ratio(tot[2],tot[4]),fpr=ratio(tot[3],tot[5]-tot[4]),
                precision=ratio(tot[2],tot[2]+tot[3]),better_seeds=int((compare.mean(0)<0).sum()),
                leave_min=min(skip) if skip else "",leave_max=max(skip) if skip else ""))
    assert len(rows)==144
    summary=[]
    for name in names:
        g=[r for r in rows if r["method"]==name]
        summary.append(dict(method=name,splits=len(g),lower_mean=sum(r["pct_vs_mean"]< -1.e-8 for r in g),
           lower_expected=sum(r["pct_vs_expected"]< -1.e-8 for r in g),
           pct_vs_mean=np.median([r["pct_vs_mean"] for r in g]),
           pct_vs_expected=np.median([r["pct_vs_expected"] for r in g]),
           recall=np.mean([r["recall"] for r in g]),fpr=np.mean([r["fpr"] for r in g])))
    put("public_splits",rows,write);put("public_summary",summary,write)


def ak(write=False):
    m=json.loads((RES/"p30_ak.json").read_text())
    assert m["code"]==sha(ROOT/"tools/p30_ak.py") and m["source"]==sha(RES/"p29_ak.json") and m["offline"]
    assert [len(m[k]) for k in ("wave","forecast","legs","turns")]==[216,36,9,9]
    rows=[]
    def aggregate(name,condition,model,cal,rule,g):
        assert len(g)==3 and sorted(x["held"] for x in g)==[1,2,3]
        if name in ("legs","turns"):assert all(len({x["fit"],x["held"],x["cal"]})==3 for x in g)
        n,big,tp,fp,miss=[sum(x[k] for x in g) for k in ("n","above","tp","fp","missed")]
        assert tp+miss==big and fp<=n-big
        return dict(test=name,condition=condition,model=model,cal=cal,rule=rule,records=3,n=n,events=big,miss=miss,
            recall=ratio(tp,big),fpr=ratio(fp,n-big),coverage=sum(x["n"]*x["coverage"] for x in g)/n,
            peak_mae_A=sum(x["n"]*x["peak_mae_A"] for x in g)/n,max_short_A=max(x["max_short_A"] for x in g))
    for col in sorted({tuple(t[k] for k in ("test","condition","model","cal","rule")) for t in m["wave"]}):
        a=[t for t in m["wave"] if tuple(t[k] for k in ("test","condition","model","cal","rule"))==col]
        rows.append(aggregate(*col,a))
    for k in ("legs","turns"):
        for mode in ("raw","adjust","upper90"):
            rows.append(aggregate(k,"normal","template" if k=="legs" else "last_peak","held_record",
                                  mode,[r for r in m[k] if r["rule"]==mode]))
    assert len(rows)==78
    put("ak_summary",rows,write);put("ak_forecast",m["forecast"],write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true");p.add_argument("--source",type=Path,default=RES)
    args=p.parse_args();public(args.source,args.write);ak(args.write)
