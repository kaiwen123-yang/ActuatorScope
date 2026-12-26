"""Extra revealed-change training and calibration groups for policy-level tests."""
from pathlib import Path
import hashlib
import json
import numpy as np
from core38 import D,DOC,SPEC,checked,raw,physical,sha,read,write,load
from latent_data38 import N,LEARN,NEW

ROOT=N/"pressure"
FIT=("nprice","nprice_shift")
CAL=("nmargin","nmargin_shift")
REVIEW=("ncheck","nstress")
for j,key in enumerate((FIT[1],CAL[1])):
    SPEC[key]=(3802402+j,1024,160,"future")


def split(tag):
    # Experiment-side randomization, independent of events, features and outcome labels.
    n=SPEC[tag][1]
    return np.random.default_rng([3802444,SPEC[tag][0]]).integers(6101,6104,n)


def verify():
    used=set()
    def check(u,r):
        for a,b in zip(u,r,strict=True):
            sig=hashlib.sha256(a[:48].astype("<d").tobytes()+b[:48].astype("<d").tobytes()).digest()
            assert sig not in used
            used.add(sig)
    for p in sorted((D/"raw").glob("*.visible.npz")):
        v=load(p,"cmd","packet")
        check(v["cmd"][::2],v["packet"][::2])
    for p in sorted((D/"information").glob("*_38016*.npz")):
        v=load(p,"commands","packet")
        check(v["commands"],v["packet"])
    entries={}
    for tag in (*FIT,*CAL,*REVIEW):
        v=checked(tag,"visible",("cmd","packet"))
        np.testing.assert_array_equal(v["cmd"][::2,:48],v["cmd"][1::2,:48])
        np.testing.assert_array_equal(v["packet"][::2,:48],v["packet"][1::2,:48])
        assert sha(physical(tag))==read(physical(tag).with_suffix(".json"))["sha"]
        meta=read(raw(tag,"index"))
        assert meta["teacher"]==sha(raw(tag,"teacher"))
        entries[tag]=dict(**meta,physics=sha(physical(tag)),
            assigned=np.bincount(split(tag)-6101,minlength=3).tolist())
    write(ROOT/"data.json",dict(checked=len(used),groups=entries))
    print(len(used),{k:v["assigned"]for k,v in entries.items()})


def main():
    import prepare38
    import plant38
    prepare38.fit37.motor.setup()
    for k in (FIT[1],CAL[1]):
        if not raw(k,"index").exists():
            plant38.create(k)
        assert read(raw(k,"index"))["spec"]==list(SPEC[k])
        if not physical(k).with_suffix(".json").exists():
            prepare38.prepare(k)
    verify()


if __name__=="__main__":
    main()
