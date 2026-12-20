"""Reproduce paired P22 statistics on a CPU using only public records and NumPy."""
from pathlib import Path
import json
import csv
import argparse
import io
import math
import numpy as np
from p21_score import compare,sha,check_code,OUT

KINDS=("full","blind","ungated","no_bias","unpenalized","no_filter","matched","gru","prior_only")
OLD=("p21_guided","p21_gru","p21_gru_gate")
SEEDS=(5101,5102,5103)
METRICS=("q_mrad","iq_A","shaft_Nm","dq_mrad","regret_mrad","inertia_kgm2","delay_ms")
# Fixed approximate lower/upper quartiles of mean gate, 19122001 training fold only.
LOW,HIGH=.30163854,.42718046


def table(name,rows,write):
    path=OUT/("p22_"+name+".csv")
    if write:
        s=io.StringIO()
        w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,".10g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
        path.write_bytes(s.getvalue().encode())
    with path.open(encoding="utf8",newline="") as stream:
        saved=list(csv.DictReader(stream))
    assert len(saved)==len(rows)
    for a,b in zip(rows,saved):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):
                assert math.isclose(v,float(b[k]),rel_tol=2e-8,abs_tol=1e-10),(k,v,b[k])
            else:
                assert str(v)==b[k],(k,v,b[k])
    print("PASS",name,len(rows))


def main(write):
    f=OUT/"p22_stats.npz"
    meta=json.loads(f.with_suffix(".json").read_text())
    assert meta["sha"]==sha(f) and not meta["real"] and not meta["realtime"]
    for k,v in meta["code"].items():
        check_code(k,v)
    cfg=meta["cfg"]
    assert (cfg["train"],cfg["dev"],meta["seed"])==(19122001,19122002,22122001)
    assert cfg["base"]==list(KINDS) and cfg["seeds"]==list(SEEDS)
    assert cfg["p22"]==meta["code"]["p22_fit.py"] and len(meta["inputs"])==16
    receipt=json.loads((OUT/"p21_receipt.json").read_text())
    assert cfg["data"]==receipt["cfg"]["data"]
    prev=receipt["runs"]+json.loads((OUT/"p21_gate.json").read_text())["models"]
    old={x["sha"] for x in prev}
    known={x["order"] for x in receipt["runs"]}
    labels=[f"{k}_{s}" for k in (*OLD,*KINDS) for s in SEEDS]
    assert [r["label"] for r in meta["runs"]]==labels
    assert len(set(r["sha"] for r in meta["runs"]))==36
    new=0
    for i,r in enumerate(meta["runs"]):
        assert r["steps"]==2048 and r["old"]==(i<9)==(r["sha"] in old)
        assert r["order"] in known and r["order"]==meta["runs"][i%3]["order"]
        if not r["old"]:
            new+=r["steps"]
    assert new==55296
    rows=[]; pairs=[]; byseed=[]; strengths=[]; gaps={}
    cols={k:i for i,k in enumerate(METRICS)}
    with np.load(f,allow_pickle=False) as z:
        assert z["names"].tolist()==["grid",*labels]
        for panel in ("mixed","rotor","slow","hz50"):
            n=8192 if panel=="mixed" else 2048
            a=z[panel].astype(float)
            ch=z[panel+"_choice"]
            ev=z[panel+"_evidence"].astype(float)
            assert a.shape==(37,n,7) and np.isfinite(a).all() and a.min()>=0
            assert ch.shape==(37,n) and ch.max()<=6 and ev.shape==(n,2) and np.isfinite(ev).all()
            assert ((ev[:,1]>=0)&(ev[:,1]<=1)).all()
            if panel=="hz50":
                assert (ev[:,0]==12).all()
            if panel=="slow":
                assert (ev[:,0]==59).all()
            groups={"grid":a[0]}
            for j,k in enumerate((*OLD,*KINDS)):
                y=a[1+3*j:4+3*j]
                groups[k]=y.mean(0)
                for seed,v in zip(SEEDS,y):
                    byseed.append(dict(panel=panel,model=k,seed=seed,dq_mrad=v[:,3].mean(),
                                       regret_mrad=v[:,4].mean(),delay_ms=v[:,6].mean()))
            active=ev[:,1]>=LOW
            groups["fallback_q25"]=np.where(active[:,None],groups["full"],groups["grid"])
            groups["fallback_q75"]=np.where((ev[:,1]>=HIGH)[:,None],groups["full"],groups["grid"])
            panels=[(panel,np.arange(n))]
            if panel=="mixed":
                panels.extend((k,np.arange(i,n,4)) for i,k in enumerate(("L1","L2","L3b","L4a")))
            for name,ix in panels:
                for k,v in groups.items():
                    x=v[ix]
                    gap=(x[:,3]-groups["grid"][ix,3]).reshape(256,-1).mean(1)
                    rows.append(dict(panel=name,model=k,parents=256,histories=len(ix),
                        **dict(zip(METRICS,x.mean(0))),q95_mrad=np.quantile(x[:,0],.95),
                        dq95_mrad=np.quantile(x[:,3],.95),worse_gt1=int((gap>1).sum()),
                        better_gt1=int((gap< -1).sum()),mean_slots=ev[ix,0].mean()))
                for k in ("full","fallback_q25","fallback_q75"):
                    for ref in (groups if k=="full" else ("grid","full")):
                        if k==ref:
                            continue
                        for m,j in cols.items():
                            x,y=(groups[q][ix,j].reshape(256,-1) for q in (k,ref))
                            pairs.append(compare(name,k,ref,m,x,y))
            for level,mask in (("low",ev[:,1]<LOW),("mid",active&(ev[:,1]<HIGH)),("high",ev[:,1]>=HIGH)):
                if mask.any():
                    delta=groups["full"][mask]-groups["grid"][mask]
                    strengths.append(dict(panel=panel,group=level,histories=int(mask.sum()),
                        represented_parents=int(mask.reshape(256,-1).any(1).sum()),
                        mean_gate=ev[mask,1].mean(),gap_dq_mrad=delta[:,3].mean(),
                        gap_regret=delta[:,4].mean(),gap_delay_ms=delta[:,6].mean()))
            gaps[panel]={k:v[:,3].reshape(256,-1) for k,v in groups.items()}
    for panel in ("slow","hz50"):
        for k in ("full","p21_guided","gru"):
            a,b=(gaps[q][k]-gaps[q]["grid"] for q in (panel,"rotor"))
            d=compare(panel+"_minus_rotor",k,"grid","gap_change_mrad",a,b)
            d["improvement_pct"]="NA"
            pairs.append(d)
    legacy=list(csv.DictReader((OUT/"p21_main_summary.csv").open(encoding="utf8")))
    for name,ref in [("grid","grid"),("p21_guided","base_guided"),("p21_gru","base_gru")]:
        oldrow=next(x for x in legacy if x["model"]==ref and x["panel"]=="all")
        row=next(x for x in rows if x["model"]==name and x["panel"]=="mixed")
        np.testing.assert_allclose([float(oldrow[x]) for x in ("dq_mrad","q_mrad","regret")],
                                   [row[x] for x in ("dq_mrad","q_mrad","regret_mrad")],rtol=0,atol=2e-5)
    table("summary",rows,write)
    table("pairs",pairs,write)
    table("seeds",byseed,write)
    table("evidence",strengths,write)
    print("PASS 27 new fits, 55296 steps, 9 frozen P21 fits, 3 paired new views and legacy mixed checks")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    main(ap.parse_args().write)
