"""Aggregate only already published P11 development splits and P26 per-file errors."""
import argparse,csv,json,hashlib
import numpy as np
from pathlib import Path
from p26_score import sha,table,RES,ROOT

CODES=["direct192","drive192","no_aux192","direct1000","drive1000"]
SEEDS=(5101,5102,5103)
PACK="p26_public_data.npz"
BASES=("p11_public_inputs.csv","p11_public_splits.csv","p11_public_scores.csv","p11_real_transfer_files.csv")


def read(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def inputs(source):
    items=read(source/BASES[0])
    splits=read(source/BASES[1])
    lookup={(r["dataset"],r["record"]):r for r in items}
    test=sorted((r["dataset"],r["split"],r["record"]) for r in splits if r["role"]=="evaluate")
    assert len(test)==len(set(test))==430
    clusters={(r["dataset"],r["split"],r["record"]):r["cluster"] for r in read(source/BASES[3])}
    return test,lookup,clusters


def collect(source,folder):
    keys,lookup,_=inputs(source)
    ids={item:i for i,item in enumerate(keys)}
    values=np.full((430,5,3,3),np.nan)
    tags=[]
    for sub,steps,nfits in [("external",192,198),("external_long",1000,132)]:
        fits=set()
        d=folder/"private"/sub
        for path in sorted(d.glob("*.csv")):
            for r in read(path):
                assert r["access"]=="history" and path.stem==r["dataset"]
                i=ids[r["dataset"],r["split"],r["record"]]
                assert int(r["cuts"])==int(lookup[r["dataset"],r["record"]]["cuts"])
                j=CODES.index(r["method"]+str(steps))
                k=SEEDS.index(int(r["seed"]))
                assert np.isnan(values[i,j,k]).all()
                values[i,j,k]=[float(r[q]) for q in ("rmse","end","p95")]
                fits.add(r["fit"])
        assert len(fits)==nfits
        tags.extend([[t,sha(d/"fits"/(t+".pt"))] for t in sorted(fits)])
    assert np.isfinite(values).all()
    file=RES/PACK
    assert not file.exists()
    np.savez_compressed(file,scores=values)
    rec=dict(sha=sha(file),fits=tags,steps=[192,1000],seeds=list(SEEDS),labels=CODES,
             sources={f:sha(source/f) for f in BASES},
             code={f:sha(ROOT/"tools"/f) for f in ("p26_public.py","p26_public_long.py","p26_thermal.py")})
    file.with_suffix(".json").write_text(json.dumps(rec,indent=2,sort_keys=True)+"\n")


def score(source,write):
    rec=json.loads((RES/PACK).with_suffix(".json").read_text())
    assert rec["sha"]==sha(RES/PACK) and rec["steps"]==[192,1000]
    assert len(set(x[0] for x in rec["fits"]))==330
    assert rec["labels"]==CODES and rec["seeds"]==list(SEEDS)
    for k,v in rec["sources"].items():assert sha(source/k)==v
    for k,v in rec["code"].items():assert sha(ROOT/"tools"/k)==v
    a=np.load(RES/PACK,allow_pickle=False)["scores"]
    assert a.shape==(430,5,3,3) and np.isfinite(a).all()
    keys,lookup,clusters=inputs(source)
    units={};prior={}
    for r in read(source/BASES[2]):
        if r["access"]!="history":continue
        name,split,record=r["dataset"],r["split"],r["record"]
        units[name]=r["unit"]
        prior[(name,split,record),r["method"],int(r["seed"])]=float(r["rmse"])
    rows=[];pairs=[]
    for dataset,split in sorted(set(t[:2] for t in keys)):
        ix=[i for i,key in enumerate(keys) if key[:2]==(dataset,split)]
        values=a[ix]
        groups=np.array([clusters.get(keys[i],keys[i][2]) for i in ix])
        nn={k:values[:,j,:,0] for j,k in enumerate(CODES)}
        for k in ("gru","transformer","mlp","diff","full","full_rls","cv","hold"):
            nn[k]=np.array([[prior[keys[i],k,s if k in ("gru","transformer","mlp") else 0]
                             for s in SEEDS] for i in ix])
        nrec=len(ix)
        prefix=dict(dataset=dataset,split=split,unit=units[dataset],test_files=nrec,
                    groups=len(set(groups)),cuts=sum(int(lookup[dataset,keys[i][2]]["cuts"]) for i in ix))
        rows.append(dict(**prefix,**{k:v.mean() for k,v in nn.items()},
                     **{"end_"+k:values[:,j,:,1].mean() for j,k in enumerate(CODES)},
                     best=min(nn,key=lambda k:nn[k].mean())))
        for k,b in (("drive192","direct192"),("drive192","no_aux192"),("drive1000","direct1000"),
                    ("drive1000","gru"),("drive1000","transformer")):
            diff=nn[k]-nn[b]
            avg=diff.mean(1)
            leave=[avg[groups!=g].mean() for g in set(groups) if (groups!=g).any()]
            pairs.append(dict(**prefix,model=k,reference=b,gap=avg.mean(),
                improvement_pct=-100*avg.mean()/max(1.e-12,nn[b].mean()),better_files=int((avg<0).sum()),
                better_seeds=int((diff.mean(0)<0).sum()),seed_min=diff.mean(0).min(),seed_max=diff.mean(0).max(),
                drop_min=min(leave) if leave else "",drop_max=max(leave) if leave else ""))
    table("public_summary",rows,write)
    table("public_pairs",pairs,write)
    print("PASS 330 distinct fits, 6450 file scores, 24 panel splits")
    for k,b in sorted(set((r["model"],r["reference"]) for r in pairs)):
        sub=[r for r in pairs if (r["model"],r["reference"])==(k,b)]
        print(k,b,"wins",sum(r["gap"]<0 for r in sub),"all seeds",sum(r["better_seeds"]==3 for r in sub))
    print("Best",[(r["dataset"],r["split"]) for r in rows if r["best"]=="drive1000"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",type=Path,default=RES)
    cli.add_argument("--collect",type=Path)
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    if a.collect:collect(a.source,a.collect)
    score(a.source,a.write)
