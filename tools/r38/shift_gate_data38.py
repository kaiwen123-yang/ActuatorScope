"""Separate nominal false-alarm calibration from continuous and switched program validation."""
import math
import sys
import hashlib
import itertools
import numpy as np
from scipy.special import xlogy
from scipy.stats import binom
from core38 import D,SPEC,SEEDS,SRC,signed,sha,read,load,write,save
from closed38 import export
import adapt_data38 as ad
import plant38 as base

ROOT=ad.B/"shift"
for sub in ("records","input","forecast","control","ak","stats"):
    (ROOT/sub).mkdir(exist_ok=True,parents=True)
NAMES=("regular","mix","future","moment")
NOMINAL=tuple("gcal_"+k for k in NAMES)
EVAL=tuple("geval_"+k for k in NAMES)
KINDS=("standard","vary","late")
CASES=tuple(itertools.product(EVAL,KINDS))
for anchor,tags in ((3803400,NOMINAL),(3803410,EVAL)):
    for j,tag in enumerate(tags):
        SPEC[tag]=anchor+j,512,160,("train","external_mix","future","external")[j]
LEVELS=np.array([*range(20,101,5),110,120,130,140,150,200,300])/100.
assert len(LEVELS)==24
REQUIRED=math.log(96/.05)


def bounded(count,n):
    x=count/n
    divergence=xlogy(x,x/.05)+xlogy(1-x,(1-x)/.95)
    value=n*divergence if x<.05 else 0.
    return float(value),bool(value>REQUIRED)


def check():
    valid=[]
    for k in range(513):
        value,selected=bounded(k,512)
        assert math.exp(-value)+1.e-14>=binom.cdf(k,512,.05)
        if selected:
            valid.append(k)
    assert valid==list(range(max(valid)+1))
    print("maximum alarms",max(valid))
    matrices=[(.01,.04,.10,.05),(.02,.09,.04,.07),(.05,)*4]
    for probabilities in matrices:
        ordinary=sum(probabilities)/len(probabilities)
        assert ordinary>=.05-1.e-15
        for s in (-.1,-.9,-2.,-6.):
            observed=math.prod(1.+p*math.expm1(s) for p in probabilities)
            bound=(1.+.05*math.expm1(s))**len(probabilities)
            assert observed<=bound+1.e-14
    write(ROOT/"stats/threshold_check.json",dict(maximum=max(valid),levels=LEVELS.tolist(),
             hypotheses=96,source=sha(__file__),required=REQUIRED))


def prior(tag,kind):
    k=ROOT/"input"/(tag+"_"+kind)
    return k.with_suffix(".npz"),k.with_suffix(".plant.npz"),k.with_suffix(".json")


def get(tag,kind,labels=False):
    f,g,s=prior(tag,kind)
    m=read(s)
    assert m["source"]==signed(__file__,ad.__file__,base.__file__)
    p=g if labels else f
    assert sha(p)==m["labels" if labels else "visible"]
    return load(p)


def build():
    import fit37,bank37
    fit37.motor.setup()
    assert read(ROOT/"stats/threshold_check.json")["source"]==sha(__file__)
    known=set()
    def include(u,y):
        for a,b in zip(u,y,strict=True):
            key=hashlib.sha256(a[:48].astype("<d").tobytes()+b[:48].astype("<d").tobytes()).digest()
            assert key not in known
            known.add(key)
    for directory,pattern in ((D/"raw","*.visible.npz"),(D/"latent/shift/data","*.inputs.npz"),
                              (ad.B/"data","*standard.visible.npz"),(ad.B/"data","*vary.visible.npz")):
        for p in directory.glob(pattern):
            data=load(p,"cmd","packet")
            include(data["cmd"][::2],data["packet"][::2])
    for p in (D/"information").glob("*_38016*.npz"):
        data=load(p,"commands","packet")
        include(data["commands"],data["packet"])
    history=len(known)
    items={}
    for tag in (*NOMINAL,*EVAL):
        device,u,plans,ref,noise,*_=base.design(tag)
        when=np.repeat(np.random.default_rng([3803421,SPEC[tag][0]]).integers(112,148,len(u)//2),2)
        for kind in (("standard",) if tag in NOMINAL else KINDS):
            f,g,s=prior(tag,kind)
            if not s.exists():
                z=ad.parameters(device,tag,kind)
                if kind=="late":
                    z[:,30]=when
                    np.testing.assert_array_equal(z[:,:30],ad.parameters(device,tag,"vary")[:,:30])
                x,y,_=ad.simulate(z,u)
                packet=base.ref.receive(y,noise[:,:160])
                np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
                if tag.endswith("_future"):
                    np.testing.assert_array_equal(packet[::2],packet[1::2])
                c=fit37.calibration(u,packet)
                b=bank37.observe(c,u,packet)
                save(f,cmd=u,packet=packet,ref=ref,open=plans,**b,**{"fit_"+k:q for k,q in c.items()
                            if k in ("param","normalized","residual","score")})
                # Calibration never needs teacher outcomes or future states.
                if tag in EVAL:
                    save(g,z=z,x=x,past=y[:,:,:6].astype("f"),noise=noise[:,160:])
                write(s,dict(source=signed(__file__,ad.__file__,base.__file__),visible=sha(f),
                    labels=sha(g)if tag in EVAL else None,physical=signed(fit37.__file__,bank37.__file__),
                    tag=tag,profile=kind,seed=SPEC[tag][0],arms=len(u),
                    model_counts=np.bincount(ad.assign(tag)[::2]-6101,minlength=3).tolist()))
            a=get(tag,kind)["packet"]
            if kind=="standard":
                begin=a.copy()
            if kind=="late":
                before=np.arange(160)[None]<when[:,None]
                np.testing.assert_array_equal(a[before],begin[before])
            else:
                include(u[::2],a[::2])
            items[tag+"_"+kind]=read(s)
            print(tag,kind,len(known),flush=True)
    assert len(known)==history+6144
    write(ROOT/"stats/inputs.json",dict(original=history,checked=len(known),cases=items,
        calibration=2048,validation=2048))


if __name__=="__main__":
    if sys.argv[1]=="check":
        check()
    elif sys.argv[1]=="build":
        build()
    else:
        raise ValueError(sys.argv[1])
