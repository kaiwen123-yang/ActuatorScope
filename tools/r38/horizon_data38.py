"""Same training histories, pre-planned long commands, fresh paired forecasts."""
import sys
import hashlib
from pathlib import Path
import numpy as np
from core38 import D,DOC,SRC,SEEDS,SPEC,P1,raw,physical,checked,read,write,save,load,sha,signed
from latent_data38 import N,LEARN,VALID

T=D/"duration"
for folder in ("teacher","models","pred","results","stage"):
    (T/folder).mkdir(exist_ok=True,parents=True)
FRESH=tuple("duration_"+g for g in P1)
for j,k in enumerate(FRESH):
    SPEC[k]=(3803100+j,512,224 if P1[j]=="long"else 160,P1[j])
STUDY=("belief","point","neural","nodiff")
STAGES=("short","long")
FIRST=(*LEARN,VALID[0])


def plans(tag,v):
    seed,n,L,_=SPEC[tag]
    rng=np.random.default_rng([3803001,seed])
    ref=v["ref"][::2].astype("d")
    assert ref.shape==(n,50)
    U=lambda a,b:rng.uniform(a,b,(n,1))
    t=np.arange(50)[None]
    a=U(.026,.081)*rng.choice([-1.,1.],size=(n,1))
    ramp=lambda x:np.clip(x,0.,1.)
    pulse=a*(ramp((t+1)/6)-1.8*ramp((t-10)/6)+1.3*ramp((t-28)/9)-.5*ramp((t-41)/8))
    wave=U(.018,.082)*ramp((t+1)/6)*np.sin(t*U(.16,.45)+U(-1.,1.)+U(.0005,.007)*t*t)
    sequence=np.stack([ref,pulse,wave],1)
    old=v["cmd"][::2,-1,None]
    for j in range(50):
        sequence[:,:,j]=np.clip(np.clip(sequence[:,:,j],old-.05,old+.05),-.15,.15)
        old=sequence[:,:,j]
    # Pre-existing common tails always have identical commands at the final observed tick.
    np.testing.assert_array_equal(v["cmd"][::2,-1],v["cmd"][1::2,-1])
    return np.repeat(sequence,2,0)


def generate(tag):
    assert tag in FIRST
    import plant38
    v=checked(tag,fields=("cmd","ref"))
    h=checked(tag,"teacher",("x","z"))
    u=plans(tag,v)
    np.testing.assert_array_equal(u[::2],u[1::2])
    assert abs(u).max()<=.1500001 and abs(np.diff(u,axis=2,prepend=v["cmd"][:,-1,None,None].repeat(3,1))).max()<=.0500001
    y,_=plant38.fork(h["z"],v["cmd"],h["x"],u)
    p=T/"teacher"/(tag+".npz")
    save(p,action=u.astype("f"),truth=y[...,:6].astype("f"))
    write(p.with_suffix(".json"),dict(tag=tag,version=signed(__file__,plant38.__file__),sha=sha(p),
          population=sha(raw(tag,"teacher")),source=sha(raw(tag)),length=50,parents=SPEC[tag][1]))
    print(tag,y.shape,flush=True)


def group(tag):
    import prepare38,plant38
    assert tag in FRESH
    prepare38.fit37.motor.setup()
    plant38.create(tag)
    prepare38.prepare(tag)


def pack():
    files={}
    for k in FIRST:
        p=T/"teacher"/(k+".npz")
        r=read(p.with_suffix(".json"))
        assert r["sha"]==sha(p) and r["population"]==sha(raw(k,"teacher")) and r["source"]==sha(raw(k))
        files[k]=r["sha"]
    seen=set()
    def add(u,y):
        for a,b in zip(u,y,strict=True):
            key=hashlib.sha256(a[:48].astype("<d").tobytes()+b[:48].astype("<d").tobytes()).digest()
            assert key not in seen
            seen.add(key)
    for f in sorted((D/"raw").glob("*.visible.npz")):
        x=load(f,"cmd","packet")
        add(x["cmd"][::2],x["packet"][::2])
    for f in sorted((D/"information").glob("*_38016*.npz")):
        x=load(f,"commands","packet")
        add(x["commands"],x["packet"])
    for f in sorted((N/"shift/data").glob("*.inputs.npz")):
        x=load(f,"cmd","packet")
        add(x["cmd"][::2],x["packet"][::2])
    assert len(seen)>=115424+4096
    test={}
    for k in FRESH:
        a=read(raw(k,"index"))
        assert sha(raw(k,"teacher"))==a["teacher"] and sha(raw(k))==a["visible"]
        q=physical(k)
        assert read(q.with_suffix(".json"))["sha"]==sha(q)
        test[k]=dict(**a,physics=sha(q))
    write(T/"results/verified.json",dict(train=65536,valid=1024,additional_roots=4096,
         files=files,tests=test,unique=len(seen),base=sha(N/"results/targets.json")))
    print("verified",len(files),len(seen))


def graph():
    from queue38 import add,test
    g={}
    for k in FIRST:
        add(g,"durteacher_"+k,["horizon_data38.py","label",k],
            [f"duration/teacher/{k}.{s}"for s in ("npz","json")],["n_targets"],
            cpu=3,ram=2100,disk=65,sources=["plant38.py"])
    for k in FRESH:
        add(g,"durbank_"+k,["horizon_data38.py","new",k],
            [f"raw/{k}.{s}"for s in ("visible.npz","teacher.npz","json")]+
            [f"physics/{k}.{s}"for s in ("npz","json")],["n_score"],
            cpu=2,ram=3300,gpu=3700,disk=140,sources=["plant38.py","prepare38.py"])
    add(g,"dursplit",["horizon_data38.py","pack"],["duration/results/verified.json"],list(g),ram=3600)
    print(len(g),test(g))
    write(DOC/"horizon_data.json",g)


if __name__=="__main__":
    op=sys.argv[1]
    if op=="label":
        generate(sys.argv[2])
    elif op=="new":
        group(sys.argv[2])
    elif op=="pack":
        pack()
    elif op=="graph":
        graph()
    else:
        raise SystemExit("unknown data job")
