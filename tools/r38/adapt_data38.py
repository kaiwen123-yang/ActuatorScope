"""Extra paired mechanics with per-device concealed inner control. Scoring path only."""
import sys
import ctypes as ct
import fcntl,hashlib
from functools import lru_cache
import subprocess as sp
import numpy as np
from core38 import D,SRC,SPEC,SEEDS,signed,sha,save,write,read,load,checked
from latent_data38 import N
import plant38 as base
import laws37

B=D/"adapt"
for folder in ("data","assess","ak","forecast","loop","tables","tmp"):
    (B/folder).mkdir(parents=True,exist_ok=True)
TAGS=("ad_regular","ad_mix","ad_future","ad_moment")
KINDS=("standard","vary","late")
CASES=tuple((k,s)for k in TAGS for s in KINDS)
for j,k in enumerate(TAGS):
    SPEC[k]=(3803300+j,512,160,("train","external_mix","future","external")[j])


def program():
    revise=base.replace_once
    cpp=revise(base.CPP,"drag,external;","drag,external,kp,kd,speed,back,gain,band;")
    cpp=revise(cpp,"double r=(22.*(x.r-x.a)-.17*x.v)/.60;", """
 double r=(22.*(x.r-x.a)-.17*x.v)/.60;
 if(kp>0.){
   double q=(kp*(x.r-x.a)-kd*x.v)/.60;
   q-=clamp(q,-band,band);
   r=q/sqrt(1.+q*q/(limit*limit));
 }""")
    cpp=revise(cpp,"800.*(clamp(r,-limit,limit)-x.i)-12*x.v,pole*(u-x.r)",
              "(kp>0.?speed:800.)*(clamp(r,-limit,limit)-x.i)-(kp>0.?back:12.)*x.v,"
              "(kp>0.?gain*pole:pole)*(u-x.r)")
    cpp=revise(cpp,"param+i*24","param+i*31")
    cpp=revise(cpp,"x=(k<p[16]?m0:m1).frame(", """
     Model obj=k<p[16]?m0:m1;
     if(k>=p[30]){
       obj.kp=p[24];obj.kd=p[25];obj.speed=p[26];obj.back=p[27];obj.gain=p[28];obj.band=p[29];
     }
     x=obj.frame(""")
    return cpp


@lru_cache(None)
def kernel():
    cpp=program()
    so=B/"tmp"/("program_"+hashlib.sha256(cpp.encode()).hexdigest()[:20]+".so")
    with (B/"tmp/control.lock").open("a")as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix(".part")
            sp.run(["g++","-std=c++17","-O3","-fPIC","-shared","-ffp-contract=off","-fopenmp",
                    "-x","c++","-","-o",str(tmp)],input=cpp,text=True,check=True)
            tmp.replace(so)
    f=ct.CDLL(str(so)).integrate38
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*7
    f.restype=None
    return f


def simulate(z,u,x=None,prev=None,start=0,sub=4,dense=False):
    n,h=u.shape
    if x is None:
        x,prev=np.zeros((n,10)),np.zeros(n)
    assert z.shape==(n,31) and x.shape==(n,10) and prev.shape==(n,) and sub in (4,8)
    args=[np.ascontiguousarray(a,"d")for a in (z,x,prev,u)]
    answers=[np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6) if dense else 0)]
    kernel()(n,h,start,sub,int(dense),*[a.ctypes.data for a in args+answers])
    assert all(np.isfinite(a).all()for a in answers)
    return answers


def parameters(z,tag,kind):
    seed,n=SPEC[tag][:2]
    rng=np.random.default_rng([3803321,seed])
    values=rng.uniform([14,.09,450,7,.72,0.],[29,.29,1020,17,1.22,.04],size=(n,6))
    start=np.full(len(z),dict(standard=5000,vary=0,late=136)[kind])
    return np.column_stack([z,np.repeat(values,2,axis=0),start])


def assign(tag):
    seed,n=SPEC[tag][:2]
    return np.repeat(np.random.default_rng([3803322,seed]).integers(6101,6104,n),2)


def files(tag,kind):
    path=B/"data"/(tag+"_"+kind)
    return path.with_suffix(".visible.npz"),path.with_suffix(".hidden.npz"),path.with_suffix(".json")


def get(tag,kind,teacher=False):
    p,q,r=files(tag,kind)
    meta=read(r)
    assert meta["program"]==signed(__file__,base.__file__)
    src=q if teacher else p
    assert sha(src)==meta["truth"if teacher else "input"]
    return load(src)


def future(h,v):
    n,k,t=v["open"].shape
    clone=lambda a:np.repeat(a,k,0)
    output=simulate(clone(h["z"]),v["open"].reshape(n*k,t),clone(h["x"]),
                        clone(v["cmd"][:,-1]),160)[1]
    return output.reshape(n,k,t,10)[...,:6].astype("f")


def advance(v,h,start,action,initial,law=laws37.CONTINUE):
    state,last,packet=initial
    memory=np.zeros(len(last))
    records=[]
    feedback=[]
    for j in range(action.shape[1]):
        tick=start+j
        u,memory=laws37.reference_action(law,packet,v["ref"][:,tick].astype("d"),memory,last,action[:,j])
        assert (abs(u)<=.1500001).all() and (abs(u-last)<=law.slew+1.e-7).all()
        state,y,grid=simulate(h["z"],u[:,None],state,last,160+tick,4,True)
        packet=base.ref.receive(y[:,0],h["noise"][:,tick])
        last=u
        records.append(np.column_stack([u,y[:,0,:6],grid[:,0]]))
        feedback.append(packet)
    return np.stack(records,1),np.stack(feedback,1),(state,last,packet)


def check():
    v=checked("pilot")
    h=checked("pilot","teacher")
    u=v["cmd"]
    probes=[]
    for kind in KINDS:
        z=parameters(h["z"],"pilot",kind)
        x,y,g=simulate(z,u,dense=True)
        if kind=="standard":
            np.testing.assert_array_equal(h["x"],x)
            np.testing.assert_array_equal(h["past"],y[...,:6].astype("f"))
            initial=y.copy()
        if kind=="late":
            np.testing.assert_array_equal(initial[:,:136],y[:,:136])
            assert abs(initial[:,136:]-y[:,136:]).max()>.01
        a,b,_=simulate(z,u[:,:136])
        end,tail,_=simulate(z,u[:,136:],a,u[:,135],136)
        np.testing.assert_array_equal(tail,y[:,136:])
        np.testing.assert_array_equal(end,x)
        alt=simulate(z,u,sub=8)[1]
        error=np.sqrt(np.mean((alt-y)**2,1))
        probes.append(dict(mode=kind,q_mrad=float(1000.*error[:,3].max()),shaft_Nm=float(error[:,4].max())))
    print(probes)
    write(B/"data/pilot.json",dict(checks=probes,version=sha(__file__),plant=sha(base.__file__)))


def prepare():
    import fit37
    import bank37
    fit37.motor.setup()
    assert read(B/"data/pilot.json")["version"]==sha(__file__)
    seen=set()
    def append(u,y):
        for c,r in zip(u,y,strict=True):
            h=hashlib.sha256(c[:48].astype("<d").tobytes()+r[:48].astype("<d").tobytes()).digest()
            assert h not in seen
            seen.add(h)
    for root,pattern in [(D/"raw","*.visible.npz"),(N/"shift/data","*.inputs.npz")]:
        for f in sorted(root.glob(pattern)):
            a=load(f,"cmd","packet")
            append(a["cmd"][::2],a["packet"][::2])
    for p in sorted((D/"information").glob("*_38016*.npz")):
        data=load(p,"commands","packet")
        append(data["commands"],data["packet"])
    old=len(seen)
    records={}
    for tag in TAGS:
        before,u,plans,ref,noise,*_=base.design(tag)
        for kind in KINDS:
            p,q,r=files(tag,kind)
            if not r.exists():
                z=parameters(before,tag,kind)
                x,y,grid=simulate(z,u)
                packet=base.ref.receive(y,noise[:,:160])
                np.testing.assert_array_equal(packet[::2,:48],packet[1::2,:48])
                if tag=="ad_future":
                    np.testing.assert_array_equal(packet[::2],packet[1::2])
                init=fit37.calibration(u,packet)
                b=bank37.observe(init,u,packet)
                save(p,cmd=u,packet=packet,ref=ref,open=plans,**b)
                save(q,z=z,x=x,noise=noise[:,160:],past=y[:,:,:6].astype("f"))
                write(r,dict(tag=tag,kind=kind,input=sha(p),truth=sha(q),program=signed(__file__,base.__file__),
                        bank=signed(bank37.__file__,fit37.__file__),assignment=np.bincount(
                        assign(tag)[::2]-6101,minlength=3).tolist()))
            v=get(tag,kind)
            if kind=="standard":
                start=v["packet"][:,:136].copy()
            if kind=="late":
                np.testing.assert_array_equal(start,v["packet"][:,:136])
            else:
                append(v["cmd"][::2],v["packet"][::2])
            records[r.stem]=read(r)
            print(tag,kind,flush=True)
    assert len(seen)==old+4096
    write(B/"data/groups.json",dict(sources=records,independent=2048,prior=old,distinct=len(seen)))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        check()
    elif sys.argv[1]=="prepare":
        prepare()
    else:
        raise ValueError(sys.argv[1])
