"""Build eight physical references solely from command and packet histories."""
import sys
import hashlib
from pathlib import Path

from core38 import *
import torch as t
import fit37
import bank37
from base37 import SCALE


def prepare(tag):
    w = checked(tag, fields=("cmd","packet","plans"))
    u,r = w["cmd"],w["packet"]
    cal = fit37.calibration(u,r)
    for a in cal.values():
        np.testing.assert_array_equal(a[::2],a[1::2])
    b = bank37.observe(cal,u,r)
    b["plans"] = bank37.branch(b,w["plans"])
    if SPEC[tag][3]=="future":
        for a in b.values():
            np.testing.assert_array_equal(a[::2],a[1::2])
    if tag in PILOT:
        # Perturb only late packets and check that earlier physical predictions and evidence are causal.
        alt = r.copy()
        alt[:,120:] *= -.5
        b2 = bank37.observe(cal,u,alt)
        for k, end in [("coast",72),("taps",9),("evidence",9)]:
            np.testing.assert_array_equal(b[k][:,:end],b2[k][:,:end])
        np.testing.assert_allclose(b["plans"][:,1,:2],b["plans"][:,3,:2],atol=1e-6)
    f = physical(tag)
    save(f,**b,**{"fit_"+k:a for k,a in cal.items()})
    write(f.with_suffix(".json"),dict(sha=sha(f),visible=sha(raw(tag)),parents=len(u)//2,
          version=signed(__file__,fit37.__file__,bank37.__file__,bank37.chart.__file__,bank37.evidence.__file__),
          median_fit=float(np.median(cal["score"])),peak_mib=t.cuda.max_memory_allocated()/2**20))
    print("bank",tag,len(u)//2,flush=True)


def distinct():
    used = set()
    def add(u,r):
        for a,b in zip(u[::2,:48],r[::2,:48]):
            x = hashlib.sha256(a.astype("<d").tobytes()+b.astype("<d").tobytes()).digest()
            assert x not in used, "duplicate initial calibration"
            used.add(x)
    # Old references and training roots used for the new forecasts.
    import draw37
    from base37 import D as OLD
    for tag in draw37.SET:
        x = load(draw37.basic_paths(tag)[0],"commands","rx")
        add(x["commands"],x["rx"])
    for f in (OLD/"tasks").glob("*.observe.npz"):
        x = load(f,"cmd","packet")
        add(x["cmd"],x["packet"])
    for f in (OLD/"query/primary").glob("*.npz"):
        x = load(f,"u","r")
        add(x["u"],x["r"])
    for f,a,b in [(OLD/"cross/common.npz","commands","rx"),(OLD/"readout/initial.npz","u0","r0")]:
        x = load(f,a,b)
        add(x[a],x[b])
    for f in (OLD/"moments/fresh").glob("*_public.npz"):
        x = load(f,"cmd","packet")
        add(x["cmd"],x["packet"])
    old = len(used)
    inputs = {}
    for tag in SPEC:
        a = checked(tag,fields=("cmd","packet"))
        add(a["cmd"],a["packet"])
        m = read(raw(tag,"index"))
        b = read(physical(tag).with_suffix(".json"))
        assert sha(physical(tag))==b["sha"] and m["visible"]==b["visible"] and sha(raw(tag,"teacher"))==m["teacher"]
        inputs[tag] = dict(**m,physics=b["sha"])
    assert len(used)-old == sum(v[1]for v in SPEC.values())
    write(D/"results/split.json",dict(previous=old,added=len(used)-old,inputs=inputs))
    print(old, len(used)-old)


if __name__ == "__main__":
    if sys.argv[1]=="distinct":
        distinct()
    else:
        fit37.motor.setup()
        for name in sys.argv[1:]:
            prepare(name)
