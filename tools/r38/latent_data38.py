"""New development roots for a latent-state intervention test. Never inspect sealed runs."""
import hashlib
import sys
from pathlib import Path
import numpy as np
from core38 import D, DOC, SRC, SPEC, TRAIN, P1, LOOP, raw, checked, sha, load, write, read, physical

N=D/"latent"
for folder in ("models","state","pred","results","control","logs","tmp","blocks","pressure"):
    (N/folder).mkdir(mode=0o700,exist_ok=True,parents=True)
EXTRA=tuple(f"ntrain{j:02d}" for j in range(32))
LEARN=(*TRAIN,*EXTRA)
VALID=("nvalid","nprice","nmargin")
FORECAST=tuple("np_"+x for x in P1)
POLICY=tuple("nc_"+x for x in (*LOOP,"moment"))
LATE=("ncheck","nstress")
NEW=(*EXTRA,*VALID,*FORECAST,*POLICY,*LATE)
for j,tag in enumerate(EXTRA):
    case=("external_mix","external","train","external_mix","heavy","external","move","external_mix")[j%8]
    SPEC[tag]=(3802000+j,1024,224 if j%4==3 else 160,case)
for j,tag in enumerate(VALID):
    SPEC[tag]=(3802100+j,1024,160,"train")
for j,tag in enumerate(FORECAST):
    SPEC[tag]=(3802200+j,1024,224 if P1[j]=="long" else 160,P1[j])
for j,(tag,case) in enumerate(zip(POLICY,("ordinary","heavy","restart","future","external_mix","external"))):
    SPEC[tag]=(3802300+j,512,160,case)
for j,(tag,case) in enumerate(zip(LATE,("train","future"))):
    SPEC[tag]=(3802400+j,1024,160,case)
assert len(NEW)==51 and len(set(SPEC))==len(SPEC)
assert len({r[0] for r in SPEC.values()})==len(SPEC)


def graph():
    from queue38 import add, test
    tasks={}
    for tag in NEW:
        add(tasks,"nraw_"+tag,["latent_data38.py","draw",tag],
            [f"raw/{tag}.{ext}"for ext in ("visible.npz","teacher.npz","json")],
            ["score_predictions"] if tag==EXTRA[0] else [],cpu=3,disk=70,sources=["plant38.py"])
        add(tasks,"nref_"+tag,["latent_data38.py","estimate",tag],
            [f"physics/{tag}.npz",f"physics/{tag}.json"],["nraw_"+tag],
            gpu=3300,ram=4300,disk=240,sources=["prepare38.py"])
    add(tasks,"n_unique",["latent_data38.py","distinct"],["latent/results/split.json"],
        ["nref_"+tag for tag in NEW]+["separation"],ram=3400, disk=20)
    print("registered",len(tasks),test(tasks),sum(SPEC[t][1] for t in NEW))
    write(DOC/"latent_data.json",tasks)


def distinct():
    import draw37
    from base37 import D as OLD
    seen=set()
    def test(a,b):
        for u,r in zip(a,b,strict=True):
            h=hashlib.sha256(u[:48].astype("<d").tobytes()+r[:48].astype("<d").tobytes()).digest()
            assert h not in seen
            seen.add(h)
    def old(f,u,r):
        v=load(f,u,r)
        test(v[u][::2],v[r][::2])
    for name in draw37.SET:
        old(draw37.basic_paths(name)[0],"commands","rx")
    for mask,u,r in (("tasks/*.observe.npz","cmd","packet"),("query/primary/*.npz","u","r"),
            ("cross/common.npz","commands","rx"),("readout/initial.npz","u0","r0"),
            ("moments/fresh/*_public.npz","cmd","packet")):
        for f in sorted(OLD.glob(mask)):
            old(f,u,r)
    r37=len(seen)
    assert r37==read(D/"results/split.json")["previous"]
    for tag in SPEC:
        if tag not in NEW:
            v=checked(tag,fields=("cmd","packet"))
            test(v["cmd"][::2],v["packet"][::2])
    for mask in ("sep_*.visible.npz","disturbance_pilot.visible.npz","direction_*.visible.npz"):
        for f in sorted((D/"raw").glob(mask)):
            old(f,"cmd","packet")
    for f in sorted((D/"information").glob("*_38016*.npz")):
        v=load(f,"commands","packet")
        test(v["commands"],v["packet"])
    previous=len(seen)
    inputs={}
    for tag in NEW:
        v=checked(tag,fields=("cmd","packet"))
        for a in (v["cmd"],v["packet"]):
            np.testing.assert_array_equal(a[::2,:48],a[1::2,:48])
        test(v["cmd"][::2],v["packet"][::2])
        m=read(raw(tag,"index"))
        b=read(physical(tag).with_suffix(".json"))
        assert sha(physical(tag))==b["sha"] and m["visible"]==b["visible"] and sha(raw(tag,"teacher"))==m["teacher"]
        inputs[tag]=dict(**m,physics=b["sha"])
    assert len(seen)-previous==sum(SPEC[tag][1] for tag in NEW)
    note=dict(earlier_r37=r37,earlier_r38=previous-r37,added=len(seen)-previous,
              training=sum(SPEC[tag][1] for tag in LEARN),inputs=inputs,previous_split=sha(D/"results/split.json"))
    print("previous",previous,"new",note["added"],"fit",note["training"])
    write(N/"results/split.json",note)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="graph":
        graph()
    elif action=="draw":
        import plant38
        assert sys.argv[2] in NEW
        plant38.create(sys.argv[2])
    elif action=="estimate":
        import prepare38
        assert sys.argv[2] in NEW
        prepare38.fit37.motor.setup()
        prepare38.prepare(sys.argv[2])
    else:
        assert action=="distinct"
        distinct()
