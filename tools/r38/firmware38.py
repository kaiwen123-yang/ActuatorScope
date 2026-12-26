"""Independent synthetic firmware and timing deviations. Scoring-side code only."""
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from core38 import D,SPEC,raw,read,sha,load,write,save,signed
from latent_data38 import N
import plant38 as ref
import laws37

X=N/"shift"
for d in ("data","forecasts","control","monitor","tables","tmp","logs"):
    (X/d).mkdir(parents=True,exist_ok=True)
GROUPS=("regular","mix","future","moment")
TAGS=tuple("xf_"+g for g in GROUPS)
PROFILES=("base","drive","clock","both")
PAIRS=tuple((tag,kind)for tag in TAGS for kind in PROFILES)
ALL=(*PAIRS,("xf_mix","release"),("xf_moment","release"))
for j,key in enumerate(TAGS):
    SPEC[key]=(3802500+j,512,160,("train","external_mix","future","external")[j])


def program(profile):
    assert profile in (*PROFILES,"release")
    q=ref.CPP
    change=ref.replace_once
    if profile in ("drive","both"):
        q=change(q,"double r=(22.*(x.r-x.a)-.17*x.v)/.60;",
                   "double demand=(18.*(x.r-x.a)-.125*x.v)/.60;"
                   "double r=limit*tanh((demand-clamp(demand,-.025,.025))/limit);")
        q=change(q,"800.*(clamp(r,-limit,limit)-x.i)-12*x.v,pole*(u-x.r)",
                   "570.*(r-x.i)-9.6*x.v,clamp(.83*pole*(u-x.r),-7.5,7.5)")
    if profile in ("clock","both"):
        q=change(q,"double u=m<tx?old:cmd;",
                 "int dt_tx=clamp(int(tx)+(5*k+1)%7-3,1,18);double u=m<dt_tx?old:cmd;")
        q=change(q,"m+1==20-int(rx)","m+1==20-clamp(int(rx)+(3*k+2)%5-2,0,8)")
    if profile=="release":
        q=change(q,"int at=i*len+j,k=k0+j;",
                   "int at=i*len+j,k=k0+j;m1.external=p[23]*clamp((167.-k)*.25,0.,1.);")
    return q


@lru_cache(None)
def kernel(profile):
    if profile=="base":
        return ref.kernel()
    cpp=program(profile)
    path=X/"tmp"/(hashlib.sha256(cpp.encode()).hexdigest()[:16]+".so")
    with (X/"tmp/build.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(".part")
            sp.run(["g++","-O3","-std=c++17","-fopenmp","-ffp-contract=off","-fPIC","-shared",
                    "-x","c++","-","-o",str(tmp)],input=cpp,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).integrate38
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*7
    fn.restype=None
    return fn


def simulate(profile,z,u,x=None,old=None,start=0,sub=4,dense=False):
    n,h=u.shape
    if x is None:
        x,old=np.zeros((n,10)),np.zeros(n)
    assert z.shape==(n,24) and x.shape==(n,10) and old.shape==(n,) and sub in (4,8)
    assert n and h
    a=[np.ascontiguousarray(v,dtype="d")for v in (z,x,old,u)]
    out=[np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6) if dense else 0)]
    kernel(profile)(n,h,start,sub,int(dense),*[p.ctypes.data for p in a+out])
    assert all(np.isfinite(t).all() for t in out)
    return out


def open_loop(profile,z,u,x,plans,sub=4):
    n,k,h=plans.shape
    tile=lambda a:np.repeat(a,k,0)
    out=simulate(profile,tile(z),plans.reshape(n*k,h),tile(x),tile(u[:,-1]),u.shape[1],sub)[1]
    return out.reshape(n,k,h,10)[...,:6]


def advance(profile,v,hidden,start,offsets,initial,law=laws37.CONTINUE):
    x,prev,obs=initial
    ulist,received=[],[]
    mem=np.zeros(len(prev))
    for j in range(offsets.shape[1]):
        k=start+j
        cmd,mem=laws37.reference_action(law,obs,v["ref"][:,k].astype("d"),mem,prev,offsets[:,j])
        x,y,cost=simulate(profile,hidden["z"],cmd[:,None],x,prev,160+k,4,True)
        assert abs(cmd).max()<=.1500001 and abs(cmd-prev).max()<=law.slew+1.e-7
        step=np.column_stack([cmd,y[:,0,:6],cost[:,0]])
        ulist.append(step)
        obs=ref.ref.receive(y[:,0],hidden["noise"][:,k])
        received.append(obs)
        prev=cmd
    return np.stack(ulist,1),np.stack(received,1),(x,prev,obs)


def begin(v,h):
    return h["x"].copy(),v["cmd"][:,-1].copy(),v["packet"][:,-1].copy()


def names(tag,kind):
    profile="base" if kind=="release" else kind
    assert (tag,profile) in PAIRS
    p=X/"data"/(tag+"_"+profile)
    return p.with_suffix(".inputs.npz"),p.with_suffix(".teacher.npz"),p.with_suffix(".json")


def read_case(tag,kind,teacher=False):
    u,h,m=names(tag,kind)
    f=h if teacher else u
    info=read(m)
    assert info["source"]==signed(__file__,ref.__file__) and info["target" if teacher else "input"]==sha(f)
    return load(f)


def assignment(tag):
    # Same seed for both arms, all firmware variants, both lags and every policy.
    return np.random.default_rng([3802551,SPEC[tag][0]]).integers(6101,6104,SPEC[tag][1])


def pilot():
    from core38 import checked
    v=checked("pilot")
    a=checked("pilot","teacher")
    z,u=a["z"],v["cmd"]
    checks=[]
    for kind in (*PROFILES,"release"):
        x,h,_=simulate(kind,z,u)
        q=open_loop(kind,z,u,x,v["plans"])
        if kind in ("base","release"):
            np.testing.assert_array_equal(x,a["x"])
            np.testing.assert_array_equal(h[...,:6].astype("f"),a["past"])
            if kind=="base":
                np.testing.assert_array_equal(a["truth"],q.astype("f"))
                anchor=q
            else:
                np.testing.assert_array_equal(anchor[:,:,:4],q[:,:,:4])
                assert abs(anchor[:,:,4:]-q[:,:,4:]).max()>.01
        y,b,_=simulate(kind,z,u[:,:73])
        end,c,_=simulate(kind,z,u[:,73:],y,u[:,72],73)
        np.testing.assert_array_equal(end,x)
        np.testing.assert_array_equal(h,np.concatenate((b,c),1))
        high=simulate(kind,z,u,sub=8)[0]
        test=open_loop(kind,z,u,high,v["plans"],8)
        diff=np.sqrt(np.mean((test-q)**2,(1,2)))
        checks.append(dict(profile=kind,arm_count=len(x),cases=q.shape[1],
                  largest_q_mrad=float(1.e3*diff[:,3].max()),largest_shaft_Nm=float(diff[:,4].max()),
                  program=hashlib.sha256(program(kind).encode()).hexdigest()))
    write(X/"tables/pilot.json",dict(source=signed(__file__,ref.__file__),groups=checks))
    print(checks)


def prepare():
    import fit37
    import bank37
    fit37.motor.setup()
    assert read(X/"tables/pilot.json")["source"]==signed(__file__,ref.__file__)
    hashes=set()
    def add(u,r):
        for a,b in zip(u,r,strict=True):
            token=hashlib.sha256(a.astype("<d").tobytes()+b.astype("<d").tobytes()).digest()
            assert token not in hashes
            hashes.add(token)
    for path in sorted((D/"raw").glob("*.visible.npz")):
        a=load(path,"cmd","packet")
        add(a["cmd"][::2,:48],a["packet"][::2,:48])
    for path in sorted((D/"information").glob("*_38016*.npz")):
        a=load(path,"commands","packet")
        add(a["commands"][:,:48],a["packet"][:,:48])
    count=len(hashes)
    cases={}
    for tag in TAGS:
        z,u,plans,goal,noise,*_=ref.design(tag)
        for kind in PROFILES:
            p,g,m=names(tag,kind)
            if not m.exists():
                x,tape,_=simulate(kind,z,u)
                packet=ref.ref.receive(tape,noise[:,:160])
                assert all(np.isfinite(a).all()for a in (x,tape,packet))
                np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
                if tag=="xf_future":
                    np.testing.assert_array_equal(packet[::2],packet[1::2])
                    np.testing.assert_array_equal(x[::2],x[1::2])
                fit=fit37.calibration(u,packet)
                for a in fit.values():
                    np.testing.assert_array_equal(a[::2],a[1::2])
                b=bank37.observe(fit,u,packet)
                b["plans"]=bank37.branch(b,plans)
                save(p,cmd=u,packet=packet,ref=goal,open=plans,**b,**{"fit_"+k:v for k,v in fit.items()})
                save(g,z=z,x=x,past=tape[:,:,:6].astype("f"),noise=noise[:,160:])
                write(m,dict(source=signed(__file__,ref.__file__),input=sha(p),target=sha(g),
                      version=signed(fit37.__file__,bank37.__file__),seed=SPEC[tag][0],profile=kind,
                      assignments=np.bincount(assignment(tag)-6101,minlength=3).tolist(),
                      median_fit=float(np.median(fit["score"]))))
            assert sha(p)==read(m)["input"] and sha(g)==read(m)["target"]
            cases[f"{tag}_{kind}"]=sha(m)
            a=load(p,"cmd","packet")
            add(a["cmd"][::2,:48],a["packet"][::2,:48])
            print(tag,kind,read(m)["median_fit"],flush=True)
    assert len(hashes)==count+8192
    write(X/"tables/inputs.json",dict(cases=cases,previous=count,fingerprints=len(hashes),parents=2048))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        assert sys.argv[1]=="prepare"
        prepare()
