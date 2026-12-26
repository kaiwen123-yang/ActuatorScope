"""Paired independent audit of the held program comparison and late-release information boundary."""
from collections import defaultdict
import csv
import numpy as np
from scipy.stats import t as student
from core38 import D,DOC,read,write,sha,load
from firmware38 import X,ALL,PAIRS,read_case,names
from firmware_predict38 import STORE,SIG,ACTORS,file
from training_report38 import emit

S=X/"tables"


def check():
    data={}
    for s in ("prediction","comparisons","shift","seeds"):
        with (S/f"firmware_{s}.csv").open() as f:
            data[s]=list(csv.DictReader(f))
    y=read(SIG)
    assert y["files"]==528 and len(y["actors"])==33
    assert sha(S/"inputs.json")==y["inputs"]
    seed={(r["group"],r["method"],int(r["seed"])):r for r in data["seeds"]}
    assert len(seed)==594
    biggest=0.
    cases=0
    nominal={}
    for tag,profile in ALL:
        label=tag+"_"+profile
        p=S/(label+".npz")
        a=load(p)
        meta=read(p.with_suffix(".json"))
        assert meta["sha"]==sha(p) and meta["source"]==sha(SIG)
        assert meta["teacher"]==sha(names(tag,profile)[1])
        if profile=="release":
            b=load(S/(tag+"_base.npz"))
            for field in ("truth","sequence","grid"):
                np.testing.assert_array_equal(a[field][:,:,:4],b[field][:,:,:4])
                np.testing.assert_array_equal(a[field][::2],b[field][::2])
        pool=defaultdict(list)
        for m,s in ACTORS:
            path=file(m,s,tag,profile)
            proof=STORE/f"{m}_{s}.json"
            assert sha(proof)==y["actors"][proof.stem]
            assert sha(path)==read(proof)["files"][path.name]
            if profile=="release":
                assert path==file(m,s,tag,"base")
            q=load(path,"open","sequence")
            common={}
            for n,key,factor in [(3,"q_mrad",1000.),(4,"shaft_Nm",1.)]:
                d=q["open"][...,n].astype(float)-a["truth"][...,n].astype(float)
                val=np.linalg.norm(d.reshape(len(d),-1),axis=1)/np.sqrt(d.shape[1]*d.shape[2])
                closed=q["sequence"][...,n+1].astype(float)-a["sequence"][...,n+1]
                value=np.linalg.norm(closed,axis=2).mean(1)/np.sqrt(closed.shape[2])
                common[key]=val.reshape(-1,2).mean(1)*factor
                common["feedback_"+key]=value.reshape(-1,2).mean(1)*factor
            pool[m].append(common)
            for k,r in common.items():
                biggest=max(biggest,abs(r.mean()-float(seed[label,m,s][k])))
        values={m:{k:np.mean([z[k] for z in u],0) for k in u[0]}for m,u in pool.items()}
        if profile=="base":
            nominal[tag]=values["belief"]
        for r in data["comparisons"]+data["shift"]:
            if r["group"]!=label:
                continue
            metric=r["metric"]
            other=nominal[tag] if r["reference"]=="same_base" else values[r["reference"]]
            x=other[metric]-values["belief"][metric]
            n=len(x)
            err=x.std(ddof=1)*-student.ppf(.025/int(r["family"]),n-1)/np.sqrt(n)
            np.testing.assert_allclose([x.mean(),x.mean()-err,x.mean()+err],
                [float(r[k]) for k in ("gain","low","high")],rtol=0.,atol=1.e-9)
            assert int(r["positive"])==(x.mean()>err) and int(r["negative"])==(x.mean() < -err)
            cases+=1
        print(label,cases,biggest,flush=True)
    assert cases==416 and biggest<1.e-10
    for k,v in data.items():
        emit("firmware_"+k,v)
    write(DOC/"firmware_audit.json",dict(source=sha(__file__),lock=sha(SIG),files=528,
         replayed_seed_rows=len(seed),paired_cases=cases,max_difference=biggest))


if __name__=="__main__":
    check()
