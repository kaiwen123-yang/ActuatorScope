"""Registered block perturbations, causal input construction and validation labels."""
from pathlib import Path
import sys
import numpy as np
from core38 import D, SPEC, raw, physical, read, write, save, sha, load, checked, signed
import plant38 as teacher
import prepare38 as adapter

HOME = D/"separate"
HOME.mkdir(exist_ok=True)
NOISE = ("t01","t03","t05","t07")
FIT = ("t09","t11","t13","t15")
GROUP = ("same","mass","dry","multi","moment","combined","release","exchange")
MECH = ("stationary","load","dry","mix","external","external_mix","move","inertia")
AGES = (1,2,4,8,16,32)
PILOT = "disturbance_pilot"
EVAL = tuple("sep_"+v for v in GROUP)
SPEC[PILOT] = 3801619,64,160,"train"
for j,(tag,mechanism) in enumerate(zip(EVAL,MECH)):
    SPEC[tag] = 3801620+j,512,160,mechanism


def generate(tag):
    seed,n,L,mechanism = SPEC[tag]
    z,u,plans,ref,noise,group,gap,restart = teacher.design(tag)
    if tag!=PILOT and mechanism not in ("stationary","move","inertia"):
        rng = np.random.default_rng([seed,38121])
        age = np.array(AGES)[rng.permutation(n)%6]
        z[1::2,16] = L-age
    end,y,_ = teacher.simulate(z,u)
    packet = teacher.ref.receive(y,noise[:,:L])
    before = (np.arange(L)[None]<z[1::2,16,None])&(group!="preload")[:,None]
    np.testing.assert_array_equal(packet[::2][before],packet[1::2][before])
    np.testing.assert_array_equal(plans[::2],plans[1::2])
    wave,_ = teacher.fork(z,u,end,plans)
    save(raw(tag),cmd=u,packet=packet,plans=plans,ref=ref)
    save(raw(tag,"teacher"),z=z,x=end,noise=noise[:,L:],past=y[...,:6].astype("f"),
         truth=wave[...,:6].astype("f"),label=np.array([teacher.LABELS.index(v)for v in group]))
    write(raw(tag,"index"),dict(spec=SPEC[tag],visible=sha(raw(tag)),teacher=sha(raw(tag,"teacher")),
             source=signed(__file__,teacher.__file__,teacher.ref.__file__),parents=n))
    adapter.prepare(tag)


def distinct():
    import hashlib
    observed = set()
    def update(c,r):
        for u,q in zip(c,r):
            h = hashlib.sha256(u[:48].astype("d").tobytes()+q[:48].astype("d").tobytes()).digest()
            assert h not in observed
            observed.add(h)
    for f in (D/"raw").glob("*.visible.npz"):
        a = load(f,"cmd","packet")
        update(a["cmd"][::2],a["packet"][::2])
    for f in (D/"information").glob("*_38016*.npz"):
        a = load(f,"commands","packet")
        update(a["commands"],a["packet"])
    assert len(observed)==51872+4096+64
    roots = {}
    for k in (*NOISE,*FIT,PILOT,*EVAL):
        m = read(raw(k,"index"))
        f = physical(k)
        p = read(f.with_suffix(".json"))
        assert sha(f)==p["sha"] and m["teacher"]==sha(raw(k,"teacher")) and p["visible"]==sha(raw(k))==m["visible"]
        roots[k] = dict(spec=m["spec"],visible=m["visible"],teacher=m["teacher"],physics=p["sha"])
    write(HOME/"inputs.json",dict(n=len(observed),sources=roots))
    print("distinct",len(observed),flush=True)


if __name__=="__main__":
    adapter.fit37.motor.setup()
    for k in (PILOT,*EVAL):
        generate(k)
    distinct()
