"""New paired-program teacher and input preparation. Synthetic development only."""
import sys,hashlib,fcntl
from functools import lru_cache
from pathlib import Path
import subprocess as sp
import ctypes as ct
import numpy as np
from core38 import D,DOC,SRC,SEEDS,SPEC,P1,sha,read,write,load,save,signed
import plant38 as basic
import adapt_data38 as previous
import horizon_data38 as duration
import latent_teacher38 as labels

U=D/"program"
for k in ("input","models","results","tmp","pred","control","records"):
    (U/k).mkdir(exist_ok=True,parents=True)
S=U/"results"
TRAIN=tuple(f"up_{i:02d}"for i in range(64))
PILOT="up_pilot"
VALID="up_valid"
TEST=tuple("up_pred_"+g for g in P1)
LOOP=("up_loop_ordinary","up_loop_mix","up_loop_late","up_loop_moment")
EXAM=(*TEST,*LOOP)
TRAIN_SEQ=("train","external","heavy","external_mix","train","move","rest","external_mix",
           "train","inertia","external","external_mix","train","long","train","ordinary")
for j,k in enumerate(TRAIN):
    case=TRAIN_SEQ[j%len(TRAIN_SEQ)]
    SPEC[k]=3804000+j,512,224 if case=="long" else 160,case
SPEC[PILOT]=(3803901,64,160,"train")
SPEC[VALID]=(3804100,1024,160,"train")
for j,k in enumerate(TEST):
    SPEC[k]=(3804200+j,512,224 if P1[j]=="long" else 160,P1[j])
for j,k in enumerate(LOOP):
    SPEC[k]=(3804300+j,512,160,("train","external_mix","future","external")[j])
KINDS=("standard","variable","unknown","jitter")
ACTIVE=(*TRAIN,VALID,*TEST,*LOOP)
INITIAL=np.array([22.,.17,800.,12.,1.,0.,0.])


def code(kind):
    q=previous.program()
    revise=basic.replace_once
    if kind in ("unknown","jitter"):
        q=revise(q,"double q=(kp*(x.r-x.a)-kd*x.v)/.60;",
                 "double q=(kp*(1.-.12*tanh(abs(x.v)/3.))*(x.r-x.a)-kd*x.v)/.60;")
        q=revise(q,"r=q/sqrt(1.+q*q/(limit*limit));",
                "double a=q*q/(limit*limit);r=q/sqrt(sqrt(1.+a*a));")
        q=revise(q,"(kp>0.?gain*pole:pole)*(u-x.r)",
                    "(kp>0.?clamp(gain*pole*(u-x.r),-9.5,9.5):pole*(u-x.r))")
    if kind=="jitter":
        q=revise(q,"double u=m<tx?old:cmd;",
                "int t0=kp>0.?clamp(int(tx)+(5*k+1)%7-3,1,18):int(tx);double u=m<t0?old:cmd;")
        q=revise(q,"m+1==20-int(rx)","m+1==20-(kp>0.?clamp(int(rx)+(3*k+2)%5-2,0,8):int(rx))")
    q=revise(q,"S* end, double* wave, double* cost){",
             "S* end, double* wave, double* cost,S* observed){")
    return revise(q,"prev=u[at];","if(observed)observed[at]=x;prev=u[at];")


@lru_cache(None)
def kernel(kind):
    assert kind in KINDS
    src=code(kind)
    lib=U/"tmp"/("truth_"+hashlib.sha256(src.encode()).hexdigest()[:20]+".so")
    with (U/"tmp/build.lock").open("a")as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not lib.exists():
            tmp=lib.with_suffix(".part")
            sp.run(["g++","-O3","-fPIC","-std=c++17","-fopenmp","-ffp-contract=off","-shared",
                    "-x","c++","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).integrate38
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*8
    f.restype=None
    return f


def simulate(kind,z,u,x=None,prev=None,start=0,sub=4,grid=False,states=False):
    n,h=u.shape
    if x is None:
        x,prev=np.zeros((n,10)),np.zeros(n)
    assert z.shape==(n,31) and x.shape==(n,10) and prev.shape==(n,) and sub in (4,8) and n and h
    args=[np.ascontiguousarray(a,"d")for a in (z,x,prev,u)]
    out=[np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6)if grid else 0)]
    records=np.empty((n,h,10)) if states else None
    kernel(kind)(n,h,start,sub,int(grid),*[a.ctypes.data for a in args+out],
                  records.ctypes.data if states else None)
    assert all(np.isfinite(a).all()for a in out) and (not states or np.isfinite(records).all())
    return (*out,records)


def devices(tag,z,kind):
    seed,n,L,_=SPEC[tag]
    a=previous.parameters(z,tag,"standard"if kind=="standard"else "vary")
    if kind!="standard":
        rng=np.random.default_rng([3804411,seed])
        a[:,30]=np.repeat(np.where(rng.random(n)<.60,0,L-rng.integers(5,53,n)),2)
    return a


def assign(tag):
    return np.repeat(np.random.default_rng([3804412,SPEC[tag][0]]).integers(6101,6104,SPEC[tag][1]),2)


def branch(kind,z,u,state,plans):
    n,k,h=plans.shape
    clone=lambda a:np.repeat(a,k,0)
    y=simulate(kind,clone(z),plans.reshape(n*k,h),clone(state),clone(u[:,-1]),u.shape[1])[1]
    return y.reshape(n,k,h,10)[...,:6].astype("f")


def teacher_coordinates(z,seq,ticks):
    states,classes=labels.targets(z,seq[:,ticks],ticks)
    program=np.column_stack([z[:,24:30],np.ones(len(z))])
    active=ticks[None]>=z[:,30:31]
    u=np.where(active[...,None],program[:,None],INITIAL[None,None])
    return states,classes,u.astype("f")


def interleave(values):
    size=values[0].shape
    n=size[0]//2
    return np.stack([a.reshape(n,2,*size[1:])for a in values],axis=1).reshape(-1,*size[1:])


def filenames(tag):
    f=U/"input"/tag
    return f.with_suffix(".visible.npz"),f.with_suffix(".gold.npz"),f.with_suffix(".json")


def data(tag,gold=False):
    v,y,p=filenames(tag)
    f=y if gold else v
    receipt=read(p)
    assert receipt["source"]==signature() and receipt["spec"]==list(SPEC[tag])
    assert sha(f)==receipt["gold"if gold else "visible"]
    return load(f)


def signature():
    return signed(__file__,basic.__file__,labels.__file__,previous.__file__,duration.__file__,SRC/"core38.py")


def validate():
    z,u,plans,ref,noise,*_=basic.design(PILOT)
    results=[]
    for kind in KINDS:
        dev=devices(PILOT,z,kind)
        x,y,g,trajectory=simulate(kind,dev,u,grid=True,states=True)
        if kind=="standard":
            reference=basic.simulate(z,u,dense=True)
            for a,b in zip((x,y,g),reference,strict=True):
                np.testing.assert_array_equal(a,b)
            original=y
        if kind=="variable":
            old=previous.simulate(dev,u,dense=True)
            for a,b in zip((x,y,g),old,strict=True):
                np.testing.assert_array_equal(a,b)
            saved=dev
        if kind!="standard":
            np.testing.assert_array_equal(saved,dev)
            mask=np.arange(160)<dev[:,30,None]
            np.testing.assert_array_equal(y[mask],original[mask])
        start,_,_,_=simulate(kind,dev,u[:,:93])
        end,tail,_,_=simulate(kind,dev,u[:,93:],start,u[:,92],93)
        np.testing.assert_array_equal(tail,y[:,93:])
        np.testing.assert_array_equal(end,x)
        np.testing.assert_array_equal(trajectory[:,-1],x)
        y2=simulate(kind,dev,u,sub=8)[1]
        rms=np.sqrt(np.mean((y2-y)**2,axis=1)).max(0)
        results.append(dict(profile=kind,arms=len(x),q_mrad=1000.*rms[3],shaft_Nm=rms[4],
             cpp=hashlib.sha256(code(kind).encode()).hexdigest()))
    write(S/"physics.json",dict(conditions=results,source=signature()))
    print(results,flush=True)


def prepare(tag):
    import fit37
    fit37.motor.setup()
    assert read(S/"physics.json")["source"]==signature()
    seed,n,L,_=SPEC[tag]
    z,u,plans,ref,noise,*_=basic.design(tag)
    train=tag in (*TRAIN,VALID,PILOT)
    kinds=KINDS[:2] if train else KINDS
    long=duration.plans(tag,dict(ref=ref,cmd=u))
    ticks=np.arange(51,L,4)
    assert ticks[-1]==L-1
    visible,gold=[],[]
    for kind in kinds:
        dev=devices(tag,z,kind)
        x,y,_,st=simulate(kind,dev,u,states=train)
        packet=basic.ref.receive(y,noise[:,:L])
        np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
        if kind=="standard":
            nominal=y.copy()
        else:
            pre=np.arange(L)[None]<dev[:,30,None]
            np.testing.assert_array_equal(y[pre],nominal[pre])
        fit=fit37.calibration(u,packet)
        if SPEC[tag][3]=="future":
            np.testing.assert_array_equal(packet[::2],packet[1::2])
            np.testing.assert_array_equal(x[::2],x[1::2])
        cal={"fit_"+k:val for k,val in fit.items()if k in ("param","score","normalized","residual")}
        visible.append(dict(cmd=u,packet=packet,open=plans,ref=ref,**cal))
        if train:
            physical,classes,aux=teacher_coordinates(dev,st,ticks)
            short_y=branch(kind,dev,u,x,plans)
            long_y=branch(kind,dev,u,x,long)
            gold.append(dict(target=physical,classes=classes,program=aux,
                             gold=short_y,long=long_y,action=long.astype("f")))
        else:
            gold.append(dict(z=dev,x=x,noise=noise[:,L:],past=y[:,:,:6].astype("f")))
    if train:
        a,b=[{k:interleave([r[k]for r in rows])for k in rows[0]} for rows in (visible,gold)]
        np.testing.assert_array_equal(a["cmd"][::4],a["cmd"][2::4])
        np.testing.assert_array_equal(a["cmd"][1::4],a["cmd"][3::4])
        np.testing.assert_array_equal(a["open"],np.repeat(a["open"][::4],4,0))
        np.testing.assert_array_equal(b["action"],np.repeat(b["action"][::4],4,0))
        np.testing.assert_array_equal(b["program"][::2],b["program"][1::2])
        np.testing.assert_array_equal(b["classes"][::4],b["classes"][2::4])
        np.testing.assert_array_equal(b["classes"][1::4],b["classes"][3::4])
    else:
        a,b=[{k:np.stack([r[k]for r in rows]) for k in rows[0]}for rows in (visible,gold)]
        np.testing.assert_array_equal(a["cmd"],np.broadcast_to(u,a["cmd"].shape))
    v,q,r=filenames(tag)
    save(v,**a)
    save(q,**b)
    write(r,dict(spec=SPEC[tag],visible=sha(v),gold=sha(q),source=signature(),
         profiles=kinds,calibration=sha(fit37.__file__),inputs=n*len(kinds)*2,
         prefix_change_count=int((dev[::2,30]==0).sum())))
    print(tag,n,L,len(kinds),flush=True)


def distinct():
    from initial_data38 import all_prior
    seen,insert=all_prior()
    # Include earlier calibration-only groups whose 48-packet histories were not stored.
    import initial_data38 as earlier
    for tag in earlier.REF:
        z,u,_,_,noise,*_=basic.design(tag)
        y=previous.simulate(previous.parameters(z,tag,"standard")[::2],u[::2,:48])[1]
        insert(u[::2,:48],basic.ref.receive(y,noise[::2,:48]))
    for f in sorted(earlier.Q.joinpath("data").glob("*standard.npz"))+sorted(earlier.Q.joinpath("data").glob("*vary.npz")):
        a=load(f,"cmd","packet")
        insert(a["cmd"][::2],a["packet"][::2])
    count=len(seen)
    entries={}
    for k in (PILOT,*ACTIVE):
        a=data(k)
        _,g,m=filenames(k)
        assert sha(g)==read(m)["gold"]
        if k in EXAM:
            insert(a["cmd"][0,::2],a["packet"][0,::2])
        else:
            insert(a["cmd"][::4],a["packet"][::4])
        entries[k]=read(m)
    extra=sum(SPEC[k][1]for k in (PILOT,*ACTIVE))
    assert len(seen)==count+extra
    write(S/"split.json",dict(earlier=count,additional_parents=extra,profile_counts=entries,version=signature()))
    print("parents",count,extra)


def graph():
    from queue38 import add,test
    g={}
    shared=["plant38.py","latent_teacher38.py","horizon_data38.py","adapt_data38.py",
            "initial_data38.py"]
    add(g,"up_validate",["program_data38.py","validate"],["program/results/physics.json"],
        cpu=2,sources=shared)
    for tag in (PILOT,*ACTIVE):
        add(g,"up_gen_"+tag,["program_data38.py","generate",tag],
            [f"program/input/{tag}.{s}"for s in ("visible.npz","gold.npz","json")],
            ["up_validate"],cpu=2,gpu=4300,ram=3600,disk=110,sources=shared)
    add(g,"up_separate",["program_data38.py","distinct"],["program/results/split.json"],
        ["up_gen_"+k for k in (PILOT,*ACTIVE)],cpu=2,ram=3900,sources=shared)
    print(len(g),test(g))
    write(DOC/"program_data.json",g)


if __name__=="__main__":
    job=sys.argv[1]
    if job=="generate":
        assert sys.argv[2] in (PILOT,*ACTIVE)
        prepare(sys.argv[2])
    else:
        {"validate":validate,"distinct":distinct,"graph":graph}[job]()
