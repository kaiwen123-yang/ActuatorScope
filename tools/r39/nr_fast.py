"""Reuse the three relevant application trajectories during nonlinear screening and fuse 1 ms terms."""
from nr_live import *
from mx_flow import SRC
import ctypes as ct,fcntl,subprocess as sp,hashlib
from functools import lru_cache
FAST_FILES=LIVE_SRC+("nr_fast.py","nr_terms.cpp","mx_nrclock.py")
@lru_cache(None)
def terms_fn():
    path=SRC/"nr_terms.cpp"
    flags=["-O3","-std=c++17","-march=native","-Wall","-Wextra","-Werror","-ffp-contract=off","-shared","-fPIC"]
    key=hashlib.sha256(path.read_bytes()+str(flags).encode()).hexdigest()[:20]
    root=DIR.parent/"kernel";root.mkdir(exist_ok=True,parents=True)
    final=root/("nrterms"+key+".so")
    with (root/"nr.lock").open("a")as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not final.exists():
            tmp=final.with_suffix(f".stage{os.getpid()}")
            sp.run(["g++",*flags,str(path),"-o",str(tmp)],check=True)
            tmp.replace(final)
    fn=ct.CDLL(str(final)).nr_terms;fn.restype=ct.c_int;fn.argtypes=[ct.c_void_p]*4
    return fn
def native(x,y,p):
    assert x.shape==y.shape==(2200,32)and p.shape==(12,)
    assert all(t.dtype==np.float64 and t.flags.c_contiguous for t in (x,y,p))
    out=np.empty((12,76))
    assert terms_fn()(x.ctypes.data,y.ctypes.data,p.ctypes.data,out.ctypes.data)==0
    return out
def moment(v,goal):
    x=np.column_stack((v[:,0]-goal[:,3],1000.*(v[:,3:5]-goal[:,:2]),v[:,12:24]))
    y=np.column_stack((v[:,0],abs(v[:,12:24])))
    return intervals(combine(x,y,v[:,6:12]))
def fast(packet,kernel,rate,pool=None):
    if pool is None:return prepare(packet,kernel,rate,None)
    cut,prefix,early=packet
    worlds0=[v for g in HYPOTHESES for v in candidates(cut,kernel,rate,g)]
    eye=np.ascontiguousarray(np.eye(44)[:,4:])
    submit=pool.submit
    order=(0,3,6,1,2,4,5,7,8)
    queue={k:[submit(linearise,dict(worlds0[k],basis=np.ascontiguousarray(eye[:,j:j+8])))for j in range(0,40,8)]for k in order}
    blank=[submit(replay_horizon,w,None,False,True)for w in worlds0]
    def gather(k):
        q=[v.result()for v in queue[k]]
        return dict(q[0],G=np.concatenate([u["G"]for u in q],-1))
    def search(ids,bases,h,ray,a):
        if abs(ray).max()<=1.e-10:return 0.,None,None
        histories=[None]*3;level=None;d=ray*a;gain=np.inf
        for j,base in zip(ids,bases):
            here=j//3==h
            r=replay_horizon(worlds0[j],d,trace=here)
            y=extend(r["y"],prefix)
            if not qualifies(y,base):return 0.,None,None
            if here:
                histories[j%3]=r["history"]
                if j%3==0:level=y
            gain=min(gain,float(base[1]-y[1]))
        return gain,histories,level
    tables={k:gather(k)for k in order}
    base=[extend(tables[k]["output"],prefix)for k in range(9)]
    groups=[]
    for h in range(3):
        ids=(3*h,3*h+1,3*h+2)
        for idx in (ids,(0,3,6,*ids[1:])):
            for k in ("free","smooth"):
                groups.append((h,idx,submit(solve_grid,[tables[u]for u in idx],prefix,k)))
    work=[]
    for h,idx,f in groups:
        ray=f.result();b=[base[k]for k in idx]
        work.append((ray,[submit(search,idx,b,h,ray,dose)for dose in FD_RATIOS]))
    fixed=[v.result()["history"]for v in blank]
    q=np.zeros((3,5,44,6));gain=np.zeros((3,5));levels=np.zeros((3,5,31))
    tr=np.empty((3,5,44,49));features=np.empty((3,5,3,12,76))
    def fill(h,k,p):
        for j,v in enumerate(p):features[h,k,j]=native(fixed[3*h+j],v,prefix[1][1:])
        tr[h,k]=moment(p[0],worlds0[3*h]["inputs"][4])
    jobs=[]
    for h in range(3):
        levels[h,0]=base[3*h];jobs.append(submit(fill,h,0,fixed[3*h:3*h+3]))
    for j,(ray,fs)in enumerate(work):
        h=j//4;k=j%4+1
        vals=[v.result()for v in fs]
        idx=max(range(len(vals)),key=lambda t:vals[t][0]);v,hist,level=vals[idx]
        if v>0.:
            q[h,k]=ray*FD_RATIOS[idx];gain[h,k]=v;levels[h,k]=level
            jobs.append(submit(fill,h,k,hist))
        else:levels[h,k]=levels[h,0]
        fs.clear()
    for f in jobs:f.result()
    for h,k in zip(*np.where(gain==0.)):
        if k:
            tr[h,k]=tr[h,0];features[h,k]=features[h,0]
    data=dict(moves=q,gain=gain,trace=tr,features=features,values=levels)
    return q,data,prefix,early,None,time.perf_counter()
@contextmanager
def accelerated():
    old=clock.bank,clock.select
    terms_fn();clock.bank,clock.select=fast,choose_live
    try:yield
    finally:clock.bank,clock.select=old
