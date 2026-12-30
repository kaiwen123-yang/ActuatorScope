"""Causal editable references. Keep the three KV candidates intact. All searches use the same clamps."""
from kv_live import *
from mx_flow import DIR,SRC,verify,verify_graph,Task,result,dep
from mx_kvmatch import weigh
from dx_project import active_fn
import hashlib,subprocess as sp,ctypes as ct,os,fcntl
from functools import lru_cache
from pathlib import Path
import json,sys
from base39 import export
SPACE_FILES=LIVE_FILES+("lh_space.py","mx_kvmatch.py","mx_kvcauses.py","dx_activeqp.cpp",DIR/"kvrepeat/summary/done.json")
BASE=("stay","full","near","reserve")
MENU=BASE+("late","release","wide","margin","shape","half","quarter","unload")
LSEEDS=(44101,44102,44103)
def basis_set():
    # Concatenate three independent eight-knot subspaces. No offset in the reserved slots.
    q=np.arange(20,64)
    def build(edges):return np.ascontiguousarray(np.stack([np.interp(q,edges,v,left=0.,right=0.)for v in np.eye(10)[1:-1]],1))
    b0=reserved_basis(5)
    b1=build([29,30,33,36,39,42,45,49,53,57])
    b2=build([25,26,32,38,44,50,54,56,61,64])
    bases=(b0,b1,b2)
    assert all(not a[:5].any()for a in bases)
    return bases
@lru_cache(None)
def wide_fn(width):
    if width==48:return active_fn()
    assert width==144
    s=(SRC/"dx_activeqp.cpp").read_text()
    assert s.count("W=48,K=72")==1
    s=s.replace("W=48,K=72","W=144,K=144")
    flags=["-O3","-std=c++17","-march=native","-fopenmp-simd","-mprefer-vector-width=512","-Wall","-Wextra","-Werror","-shared","-fPIC"]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True,parents=True)
    f=root/("lhqp"+hashlib.sha256((s+str(flags)).encode()).hexdigest()[:20]+".so")
    with (root/"lh_build.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not f.exists():
            tmp=f.with_suffix(".stage"+str(os.getpid()))
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=s,text=True,check=True)
            tmp.replace(f)
    fn=ct.CDLL(str(f)).active_direction
    fn.restype=ct.c_int;fn.argtypes=active_fn().argtypes
    return fn
def expanded(info,col,prefix):
    b=basis_set();basis=np.hstack(b)
    scaled=np.tile(col,3)
    grid=np.stack([[z["G"]for z in row]for row in info])
    rays=directions(info[0],col,prefix)
    for k in (1,2):
        vec=alternatives(info[k],col,prefix)
        rays.append(b[k]@vec.reshape(8,6))
    jac=np.concatenate(list(grid),axis=-1)*scaled
    # Velocity-like task direction vs the estimate of geometric redistribution. Project a
    # portion of the command tangent orthogonal to the known task normal, per knot.
    normal=info[0][0]["estimate"]["plan"][:,6:12]
    axes=np.stack([normal[np.argmax(abs(basis[:,j]))]for j in range(24)])
    axes/=np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1.e-12)
    def project(q,r):
        if not r:return q
        v=q.reshape(*q.shape[:-1],24,6)
        return (v-r*(v*axes).sum(-1,keepdims=True)*axes).reshape(q.shape)
    def solve(beta,r,load):
        a=project(jac,r);lens=np.linalg.norm(a,axis=-1)
        unit=a/np.maximum(lens[...,None],1.e-12)
        mask=lens>1.e-10
        for j in range(3):
            past=info[0][j]["output"][PEAK]<prefix[1]-DRY
            mask[j,PEAK[past]]=False
        A=np.ascontiguousarray(unit[mask])
        z=np.zeros(144);meta=np.zeros(4);rhs=np.zeros(len(A))
        cost=np.ascontiguousarray(unit[0,0:2].mean(0)+load*unit[:,6:30].mean((0,1)))
        rc=wide_fn(144)(len(A),A.ctypes.data,rhs.ctypes.data,cost.ctypes.data,.16,beta,192,z.ctypes.data,meta.ctypes.data)
        if rc or np.max(A@z)>=0.:return np.zeros((44,6))
        d=(project(z,r)*scaled).reshape(24,6)
        a=basis@d
        return a/max(1.,float((abs(a)/col[:6]).max()))
    rays.extend((solve(.75,0.,0.),solve(0.,0.,0.),solve(.75,.9,0.),solve(.55,0.,6.)))
    assert len(rays)==9
    return rays

def evaluate_ray(info,prefix,ray):
    best=0.;winner=np.zeros_like(ray)
    if abs(ray).max()>1.e-10:
        for r in FD_RATIOS:
            a=ray*r;gain=np.inf
            for z in info:
                v=extend(replay_horizon(z["estimate"],a)["y"],prefix)
                base=extend(z["output"],prefix)
                if not qualifies(v,base):break
                gain=min(gain,float(base[1]-v[1]))
            else:
                if gain>best:winner=a;best=gain
    return winner,best

def package(packet,worlds,infos,mapper=map):
    # Hypotheses can be prepared in parallel at 950 ms. No selection labels used here.
    _,prefix,_=packet
    col=motion_scales({"y":infos[0][0]["output"]})
    rays=expanded(infos,col,prefix)
    def run(ray):return evaluate_ray(infos[0],prefix,ray)
    sol=list(mapper(run,rays))
    old=sol[5][0]
    def smaller(r):
        v=old*r
        if not v.any():return v,0.
        vals=[]
        for z in infos[0]:
            q=extend(replay_horizon(z["estimate"],v)["y"],prefix);base=extend(z["output"],prefix)
            if not qualifies(q,base):return np.zeros_like(v),0.
            vals.append(float(base[1]-q[1]))
        return v,min(vals)
    order=sol[:8]+[smaller(.5),smaller(.25),sol[8]]
    moves=np.stack([np.zeros_like(old)]+[v[0]for v in order])
    gains=np.array([0.]+[v[1]for v in order])
    assert len(moves)==len(MENU)and not moves[:,:5].any()
    assert np.all((abs(moves).max((1,2))>1.e-10)==(gains>0.))
    def roll(move):
        t,values=virtual(worlds[0],move)
        return intervals(t),extend(values,prefix)
    traces,levels=zip(*mapper(roll,moves))
    return dict(moves=moves,gain=gains,trace=np.stack(traces),values=np.stack(levels))

def bank_h(packet,m,h,pool=None):
    mapper=map if pool is None else pool.map
    worlds=candidates(packet[0],m[1]["fuse"],m[3],HYPOTHESES[h])
    mats=[dict(w,basis=b)for b in basis_set()for w in worlds]
    results=list(mapper(linearise,mats))
    info=[results[k:k+3]for k in range(0,9,3)]
    return package(packet,worlds,info,mapper)
def prefix_run(s,m,w,seed,i,sub=2):
    a=controller(s,m,w);env=init_world(s,seed,i,sub);cmd=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            u=a.step(k,y)[0];cmd.append(u)
            if k==19:packet=seal(a)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return packet,a.infer(m[2]),reading(a),np.stack(cmd)
def make(s,m,w,seed,i,hide=False):
    packet,h,at,cmd=prefix_run(s,m,w,seed,i)
    if hide:h=0
    z=bank_h(packet,m,h)
    return dict(**z,cmd=cmd,obs=at[0],hidden=at[1],hyp=h,prior=packet[1][0],past=packet[1][1])
