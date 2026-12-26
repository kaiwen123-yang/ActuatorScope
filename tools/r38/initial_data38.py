"""Use a separate pre-intervention score population. No motion or payload indicators reach the score."""
from pathlib import Path
import sys,hashlib
from collections import Counter
import numpy as np
from scipy.stats import binom
from core38 import D,SRC,SEEDS,SPEC,read,write,sha,save,signed,load
import adapt_data38 as ad
import adapt38
import plant38
import fit37
import bank37
from closed38 import export

Q=ad.B/"initial"
for name in ("calibration","data","results","forecast","control"):
    (Q/name).mkdir(parents=True,exist_ok=True)
TAGS=("regular","mix","future","moment")
REF=tuple("initial_cal_"+tag for tag in TAGS)
TARGET=tuple("initial_dev_"+tag for tag in TAGS)
for base,group in ((3803600,REF),(3803610,TARGET)):
    for i,tag in enumerate(group):
        SPEC[tag]=(base+i,512,160,("train","external_mix","future","external")[i])
PROFILES=("standard","vary","late")
CASES=tuple((tag,kind)for tag in TARGET for kind in PROFILES)
CAL=Q/"calibration"
MARK=CAL/"threshold.json"
MAIN=Q/"results"
MODES=("nominal","previous","initial")


def token(tag,kind):
    assert tag in TARGET and kind in PROFILES
    f=Q/"data"/(tag+"_"+kind)
    return f.with_suffix(".npz"),f.with_suffix(".gold.npz"),f.with_suffix(".json")


def get(tag,kind,labels=False):
    a,b,r=token(tag,kind)
    f=b if labels else a
    mark=read(r)
    assert mark["calibration"]==sha(MARK) and mark["output" if labels else "input"]==sha(f)
    return load(f)


def quantile(n):
    k=next(j for j in range(1,n+1) if binom.sf(j-1,n,.95)<=.05/4)
    assert binom.sf(k-2,n,.95)>.05/4.
    return k


def signature():
    return signed(__file__,fit37.__file__,bank37.__file__,plant38.__file__,ad.__file__)


def all_prior():
    seen=set()
    def insert(u,y):
        for act,obs in zip(u,y,strict=True):
            sig=hashlib.sha256(act[:48].astype("<d").tobytes()+obs[:48].astype("<d").tobytes()).digest()
            assert sig not in seen
            seen.add(sig)
    roots=((D/"raw","*.visible.npz"),(D/"latent/shift/data","*.inputs.npz"),
           (ad.B/"data","*standard.visible.npz"),(ad.B/"data","*vary.visible.npz"),
           (ad.B/"shift/input","*standard.npz"),(ad.B/"shift/input","*vary.npz"),
           (D/"latent/factor/input","*.visible.npz"))
    for folder,mask in roots:
        for f in folder.glob(mask):
            a=load(f,"cmd","packet")
            insert(a["cmd"][::2],a["packet"][::2])
    for f in (D/"information").glob("*_38016*.npz"):
        a=load(f,"commands","packet")
        insert(a["commands"],a["packet"])
    return seen,insert


def calibrate(insert):
    n=512
    k=quantile(n)
    rows=[]
    digest={}
    for tag in REF:
        v,u,_,_,noise,*_=plant38.design(tag)
        # A single pre-intervention trace per parent; avoid creating any task forecast labels here.
        cmd=u[::2,:48]
        z=ad.parameters(v,tag,"standard")[::2]
        signals=ad.simulate(z,cmd)[1]
        y=plant38.ref.receive(signals,noise[::2,:48])
        score=fit37.calibration(cmd,y)["score"].reshape(-1)
        assert len(score)==n and np.isfinite(score).all()
        # Change the row order, the neighbours and the amount of row padding.
        order=np.random.default_rng(SPEC[tag][0]).permutation(n)
        values=[]
        for idx in np.array_split(order,3):
            values.extend(fit37.calibration(cmd[idx],y[idx])["score"].ravel())
        gap=max(abs(np.array(values)-score[order]))
        insert(cmd,y)
        f=CAL/(tag+".npz")
        save(f,score=score)
        digest[tag]=sha(f)
        rows.append(dict(group=tag,parents=n,k=k,binomial_tail=float(binom.sf(k-1,n,.95)),
             cutoff=float(np.sort(score)[k-1]),median=np.median(score),largest=float(score.max()),
             rebatched_gap=float(gap)))
        print(tag,rows[-1],flush=True)
    out=MAIN/"init_cal.csv"
    export(out,rows)
    write(MARK,dict(threshold=max(row["cutoff"]for row in rows),order=k,parents=n,reference=digest,
                maximum_batch_gap=max(row["rebatched_gap"] for row in rows),version=signature(),table=sha(out)))


def build():
    fit37.motor.setup()
    seen,insert=all_prior()
    old=len(seen)
    if not MARK.exists():
        calibrate(insert)
    else:
        assert read(MARK)["version"]==signature()
        for tag in REF:
            z,u,_,_,noise,*_=plant38.design(tag)
            y=ad.simulate(ad.parameters(z,tag,"standard")[::2],u[::2,:48])[1]
            insert(u[::2,:48],plant38.ref.receive(y,noise[::2,:48]))
    assert len(seen)==old+2048
    records={}
    for tag in TARGET:
        z,u,plans,ref,noise,*_=plant38.design(tag)
        switch=np.repeat(np.random.default_rng([3803621,SPEC[tag][0]]).integers(112,148,512),2)
        for kind in PROFILES:
            f,g,m=token(tag,kind)
            if not m.exists():
                device=ad.parameters(z,tag,kind)
                if kind=="late":
                    device[:,30]=switch
                state,trajectory,_=ad.simulate(device,u)
                sensed=plant38.ref.receive(trajectory,noise[:,:160])
                np.testing.assert_array_equal(sensed[::2,:48],sensed[1::2,:48])
                if tag.endswith("future"):
                    np.testing.assert_array_equal(sensed[::2],sensed[1::2])
                fit=fit37.calibration(u,sensed)
                obs=bank37.observe(fit,u,sensed)
                save(f,cmd=u,packet=sensed,ref=ref,open=plans,**obs,
                     **{"fit_"+k:x for k,x in fit.items()if k in ("param","normalized","score","residual")})
                save(g,z=device,x=state,past=trajectory[...,:6].astype("f"),noise=noise[:,160:])
                write(m,dict(tag=tag,profile=kind,input=sha(f),output=sha(g),seed=SPEC[tag][0],
                        calibration=sha(MARK),assignment=np.bincount(ad.assign(tag)[::2]-6101,minlength=3).tolist()))
            b=get(tag,kind)
            if kind=="standard":
                start=b["packet"].copy()
                base_score=b["fit_score"].copy()
            if kind=="late":
                mask=np.arange(160)[None]<switch[:,None]
                np.testing.assert_array_equal(start[mask],b["packet"][mask])
                np.testing.assert_array_equal(base_score,b["fit_score"])
            else:
                insert(u[::2],b["packet"][::2])
            records[m.stem]=read(m)
            print(tag,kind,flush=True)
    assert len(seen)==old+6144
    write(MAIN/"sources.json",dict(initial=read(MARK),groups=records,unique=len(seen),previous=old,
         version=signature(),nominal_calibration=2048,independent_validation=2048))


if __name__=="__main__":
    build()
