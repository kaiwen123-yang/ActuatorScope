"""Local simulated actuator benchmark. Generator and replay, no hardware libraries."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import savemat

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"tools"
DEFAULT=Path(os.getenv("P19_DATA",ROOT/"local/p19"))
OUT=ROOT/"results"
SEEDS={"train":(19122001,1024),"dev":(19122002,256),
       "stress_ref":(19122003,256),"stress":(19122003,256)}
BLOCK=32
VIEWS=("rotor","clock","direct","fine","slow")
DRIVES=("grid","near","wide","one")
LAWS=((0,0),(1,0),(1,1),(1,2),(1,3),(2,0),(2,2),(2,3))
RES=np.deg2rad([.1/6,.1/6,.1,.01,.1/6])
CHANNELS=("a_pre","q_pre","iq_pre","shaft_pre","q_post","w_post")
COLUMNS=("kp","kd","ki","limit","JL","bandwidth","gap","delay","servo","antiwindup",
         "filter","vmax","amax","asym","derating","friction")
VERSION="AS-P19-v1"
FLAGS=["-O3","-ffp-contract=off","-std=c++17","-fopenmp","-shared","-fPIC"]


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def digest(file):
    h=hashlib.sha256()
    with Path(file).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):
            h.update(b)
    return h.hexdigest()


def source():
    return {name:hashlib.sha256((HERE/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for name in ("p11_step.cpp","p19_axis.cpp","p19_bench.py")}


def store_json(file,obj):
    tmp=file.with_suffix(".part")
    tmp.write_bytes((json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
    tmp.replace(file)


def save(file,values):
    # Stable MAT-v5 header, no machine information, no timestamps.
    tmp=file.with_suffix(".tmp")
    with tmp.open("wb") as f:
        savemat(f,values,do_compression=True,oned_as="column")
        f.seek(0)
        f.write(b"MATLAB 5.0 MAT-file, ActuatorScope P19 offline simulation".ljust(116))
    tmp.replace(file)


@lru_cache(None)
def engine(folder):
    folder=Path(folder)/"build"
    folder.mkdir(parents=True,exist_ok=True)
    token=hashlib.sha256(json.dumps([source(),FLAGS],sort_keys=True).encode()).hexdigest()[:18]
    lib=folder/("axis_"+token+".so")
    if not lib.exists():
        tmp=lib.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["g++",*FLAGS,str(HERE/"p19_axis.cpp"),"-o",str(tmp)],check=True)
        tmp.replace(lib)
    e=ct.CDLL(str(lib.resolve()))
    for fn,n in ((e.axis19,9),(e.rollout,7)):
        fn.restype=None
        fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*n
    return e


def initial(u):
    x=np.zeros((len(u),19))
    x[:,[0,2,6,10,11,12,13,14,15,16,17,18]]=u[:,:1]
    return x


def rollout(e,x,p,b,ext,plan,gain,steps=4):
    n,k,t=plan.shape
    args=[np.ascontiguousarray(v,dtype=np.float64) for v in (x,p,b,ext,plan,gain)]
    require([v.shape for v in args]==[(n,19),(n,16),(n,4),(n,t),(n,k,t),(n,k)],"invalid ABI")
    require(n*k*t>0 and all(np.isfinite(a).all() for a in args),"nonfinite or empty")
    require(steps in (4,8,16,32,64),"substeps")
    require(np.isin(p[:,7],(1,2,3,4)).all() and np.isin(p[:,8],(0,1,2)).all()
            and np.isin(p[:,9],(0,1,2,3)).all() and np.isin(b[:,2],(0,1,2,3)).all(),
            "unknown category or invalid delay")
    require(not np.any((p[:,8]==2)&(p[:,9]==1)),"reserved firmware")
    require((p[:,[0,1,3,4,5,10,11,12,15]]>0).all() and (p[:,6]>=0).all()
            and (np.abs(p[:,13])<1).all() and (p[:,10]<=1).all()
            and (b[:,0]>0).all() and (b[:,1]>=0).all(),"invalid physical coefficients")
    tr=np.empty((n,k,t,6))
    final=np.empty((n,k,19))
    aux=np.empty((n,k,t,5))
    e.axis19(n,t,k,steps,*(v.ctypes.data for v in [*args,tr,final,aux]))
    require(all(np.isfinite(a).all() for a in (tr,final,aux)),"divergent rollout")
    return tr,final,aux


def design(split,pid):
    seed,size=SEEDS[split]
    require(0<=pid<size,"parent index")
    rng=np.random.default_rng([seed,pid,11])
    task=pid%4
    # A full 32-parent block balances task and firmware. Rotate each factor
    # separately so the single-factor probe is not fixed by the firmware.
    base,block=(pid//4)%8,pid//32
    mode,aw=LAWS[base]
    direction=rng.choice([-1.,1.])
    q0=rng.uniform(-.025,.025)
    amp=direction*rng.uniform(.04,.11)
    turn=rng.uniform(70.,132.)
    t=np.arange(201)
    if task==0:
        ref=q0+amp*.5*(1-np.cos(np.pi*np.minimum(1.,t/turn)))
    elif task==3:
        ref=q0+amp*np.sin(2*np.pi*t/200)
    else:
        phase=np.where(t<turn,t/turn,1+(t-turn)/(200-turn))
        ref=q0+amp*.5*(1-np.cos(np.pi*phase))
    u=np.full((2,240),q0)
    u[:,24:92]+=direction*rng.uniform(.02,.12)*np.sin(np.linspace(0,2*np.pi,68))
    if task==3:
        u[:,40:]=ref[:-1]
    if task==2:
        count=int(rng.choice([18,31,53]))
        u[:,154-count:154]-=direction*rng.uniform(.10,.28)
    u[:,154:]=q0+direction*rng.choice([-1,1])*rng.uniform(.20,.34)
    pulse=rng.choice([-1.,1.])*rng.uniform(.10,.16)
    u[:,200:214]+=np.array([[pulse],[-pulse]])
    u[:,214:228]-=np.array([[pulse],[-pulse]])
    # Candidates are prescribed before observing the hidden drive. No measured future.
    hold=np.arange(200)//17*17
    plan=np.tile(ref[hold],(7,1))
    gain=np.zeros(7)
    if task==0:
        gain[:]=[0.,-.4,-.2,.15,.35,.6,.95]
    else:
        width=rng.uniform(.025,.075)
        for j,slot in enumerate(rng.permutation(3)):
            k=(hold-51*slot)//17
            env=np.where((k>=0)&(k<=2),1-.5*abs(k-1),0.)
            delta=width*env
            if task==3:
                delta=delta*np.cos(2*np.pi*hold/200+.25)
            plan[2*j+1]+=delta
            plan[2*j+2]-=delta
    p=np.zeros((4,16))
    p[:,:4]=np.array([28.,.65,85.,2.835])*rng.uniform(.6,1.4,4)
    p[:,4]=.006*rng.uniform(.55,1.45)
    p[:,5]=rng.uniform(110,320)
    p[:,6]=rng.uniform(.00005,.0018)
    p[:,7]=rng.integers(1,5)
    p[:,8:10]=[mode,aw]
    p[:,10:13]=[rng.choice([.22,.45,1.]),rng.choice([5.,12.,1e4]),
                rng.choice([1250.,5000.,1e8])]
    p[:,13:]=[rng.uniform(-.3,.3),rng.uniform(0,.06),rng.uniform(.6,1.4)]
    # Same nuisance parameters, one local perturbation, one distribution shift,
    # and one single-factor intervention. Clip filter at physical unity.
    p[1,10:13]*=np.exp(rng.choice([-1.,1.],3)*rng.uniform(.03,.13,3))
    p[1,10]=min(1.,p[1,10])
    if p[1,10]==p[0,10]:
        p[1,10]=.95
    p[2,10]=rng.uniform(.2,1.)
    p[2,11:13]=np.exp(rng.uniform(np.log([4.,800.]),np.log([26.,14000.])))
    which=(base+block+task)%4
    col=(7,10,11,12)[which]
    if col==7:
        p[3,col]=1+(p[0,col]%4)
    else:
        p[3,col]=p[2,col]
    law=((base+2*(block%4)+block//4+task)%3 if split in ("train","dev")
         else 3 if split=="stress" else 0)
    mech=np.array([rng.uniform(100,215),rng.uniform(.16,.43),law,rng.uniform(.2,.45)])
    load=(base//2+block%4+block//4+task*2)%4
    t=np.arange(440)
    mag=rng.choice([-1.,1.])*rng.uniform(.035,.35)
    start=int(rng.integers(260,350))
    ext=np.stack([np.zeros(440),mag*np.clip((t-30)/15,0,1),
        mag*np.sin(2*np.pi*t/rng.uniform(55,180)),mag*((t>=start)&(t<start+48))])[load]
    return dict(u=u,plan=plan,gain=gain,ref=ref[1:],params=p,mech=mech,
                external=ext,category=np.array([task+1,which,load],np.int16))


def batch(split,start,count=BLOCK):
    items=[design(split,j) for j in range(start,start+count)]
    d={k:np.stack([a[k] for a in items]) for k in items[0]}
    d["u"]=d["u"].reshape(-1,240).repeat(4,0)
    d["params"]=np.tile(d["params"][:,None],(1,2,1,1)).reshape(-1,16)
    for name in ("plan","gain","ref","mech","external","category"):
        d[name]=d[name].repeat(8,0)
    d["key"]=np.array([(SEEDS[split][0],i,h,v) for i in range(start,start+count)
                       for h in range(2) for v in range(4)],np.int32)
    return d


def simulate(e,d,steps=4):
    p,b,u,ext=[d[k] for k in ("params","mech","u","external")]
    h,x,ha=rollout(e,initial(u),p,b,ext[:,:240],u[:,None],np.zeros((len(p),1)),steps)
    y,end,aux=rollout(e,x[:,0],p,b,ext[:,240:],d["plan"],d["gain"],steps)
    return dict(h=h[:,0],cut=x[:,0],terminal=end,y=y,flags=aux[...,2:].astype(np.uint8),
                mean_shaft=aux[...,0],history_flags=ha[:,0,:,2:].astype(np.uint8))


def sensors(d,tr):
    n=len(d["u"])
    require(n%8==0,"whole parents only")
    rows=tr["h"][:,:,[0,2]]
    values=np.zeros((n,5,240,2),dtype=np.int16)
    fresh=np.zeros((n,5,240),dtype=np.uint8)
    age=np.full((n,5,240),2,dtype=np.uint8)
    t=np.arange(240)
    for r in range(0,n,8):
        seed,pid=d["key"][r,:2]
        rng=np.random.default_rng([int(seed),int(pid),93])
        source=np.maximum.accumulate(np.maximum(0,t-rng.integers(1,4,240)))
        noise=rng.normal(0,.15,(240,2))
        sl=slice(r,r+8)
        for view,step in enumerate(RES):
            idx=source[t//4*4] if view==4 else source
            valid=(t>=(4 if view==4 else 3)) & (np.diff(idx,prepend=-1)>0)
            val=np.rint(rows[sl][:,idx,:]/np.array([step,.01])+noise[idx])
            require(np.max(abs(val))<=32767,"sensor overflow")
            val[:,~valid]=0
            values[sl,view]=val
            fresh[sl,view]=valid
            if view==1:
                age[sl,view,valid]=t[valid]-idx[valid]
    return dict(counts=values,fresh=fresh,age=age)


def build_split(e,split,start):
    d=batch(split,start)
    tr=simulate(e,d)
    pub={k:d[k] for k in ("u","plan","gain","ref","key")}
    pub.update(sensors(d,tr))
    lab={k:d[k] for k in ("params","mech","external","category","key")}
    lab.update(tr)
    return pub,lab


def identity(split,start):
    return dict(version=VERSION,seed=SEEDS[split][0],split=split,first=start,
                parents=BLOCK,code=source(),flags=FLAGS)


def build_block(e,path,split,start):
    require(start%BLOCK==0 and start<SEEDS[split][1],"invalid shard")
    directory=path/split/f"{start:04d}"
    directory.mkdir(exist_ok=True,parents=True)
    receipt=directory/"done.json"
    if receipt.exists():
        meta=json.loads(receipt.read_text())
        require(meta["identity"]==identity(split,start),"immutable cache version mismatch")
        for key in ("inputs","labels"):
            require(meta[key]==digest(directory/(key+".mat")),"stale cache "+key)
        return "reused"
    lock=directory/".writing"
    lock.mkdir()
    try:
        pub,lab=build_split(e,split,start)
        data=dict(identity=identity(split,start))
        for key,values in (("inputs",pub),("labels",lab)):
            f=directory/(key+".mat")
            save(f,values)
            data[key]=digest(f)
        store_json(receipt,data)
    finally:
        lock.rmdir()
    return "built"


def jobs():
    return [(split,i) for i in range(0,1024,BLOCK) for split in SEEDS if i<SEEDS[split][1]]


def generate_job(item):
    path,split,i=item
    t=time.monotonic()
    status=build_block(engine(path),path,split,i)
    print(split,i,status,round(time.monotonic()-t,3),flush=True)
    return status


def fixture(e,path):
    # Include every task, controller and actuation regime as well as the stress law.
    d0=[batch(k,0,BLOCK) for k in ("train","stress")]
    d={k:np.concatenate([v[k] for v in d0]) for k in d0[0]}
    tr=simulate(e,d)
    dest=path/"check.mat"
    save(dest,{k:np.asarray(x,dtype=np.float64) for k,x in {**d,**tr}.items()
               if k in ("u","plan","gain","ref","mech","params","external","cut","h","y","terminal")})
    print("fixture",dest,len(d["u"]),len(d["u"])*7)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=["fixture","pilot","build"])
    cli.add_argument("--root",type=Path,default=DEFAULT)
    cli.add_argument("--workers",type=int,default=4,choices=range(1,13))
    args=cli.parse_args()
    require(not args.root.is_file(),"root")
    args.root.mkdir(exist_ok=True,parents=True)
    e=engine(args.root)
    if args.action=="fixture":
        fixture(e,args.root)
    else:
        todo=jobs()[:4] if args.action=="pilot" else jobs()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            status=list(pool.map(generate_job,[(args.root,k,i) for k,i in todo]))
        print("done",len(status),"built",status.count("built"),"reused",status.count("reused"))
