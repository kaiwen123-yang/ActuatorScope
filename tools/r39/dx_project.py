"""Simultaneous approximate half-space projection for C, with an explicit certificate.
All rows and actuator constraints remain. The nonlinear candidate screen is still necessary.
"""
from dx_jointclock import *
PROJECT=JCF+("dx_project.py","dx_halfspace.cpp")

@lru_cache(None)
def project_fn():
    path=SRC/"dx_halfspace.cpp"
    flags=["-O3","-std=c++17","-march=native","-fopenmp-simd","-mprefer-vector-width=512",
           "-Wall","-Wextra","-Werror","-shared","-fPIC"]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    name=hashlib.sha256(path.read_bytes()+str(flags).encode()).hexdigest()[:20]
    dest=root/("halfspace"+name+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not dest.exists():
            tmp=dest.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++",*flags,str(path),"-o",str(tmp)],check=True)
            tmp.replace(dest)
    fn=ct.CDLL(str(dest)).project_rows
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_int,DBL,DBL,DBL,ct.c_double,ct.c_double,ct.c_int,DBL,DBL]
    return fn

def project_rows(A,b,track,goal=.24,prefer=0.,cycles=48):
    A,b,track=[np.ascontiguousarray(v,dtype="d")for v in (A,b,track)]
    n=len(A)
    assert n>0 and A.shape==(n,48)and b.shape==(n,)and track.shape==(48,)
    assert np.min(b)>=0.
    x=np.zeros(48);m=np.zeros(4)
    rc=project_fn()(n,A.ctypes.data,b.ctypes.data,track.ctypes.data,goal,prefer,cycles,
                    x.ctypes.data,m.ctypes.data)
    if rc:raise ArithmeticError(rc)
    cert=float(np.min(b-A@x))
    assert abs(cert-m[0])<1.e-8 and np.max(abs(x))<=1.+1.e-10
    if cert<=1.e-8:x*=0.
    return x,max(0.,cert)

def proximity(worlds,prefer=.0,cycles=48):
    A=np.concatenate([w["A"]for w in worlds])
    b=np.concatenate([w["b"]for w in worlds])
    gradient=np.mean([w["t"].mean(0)for w in worlds],0)
    d,m=project_rows(A,b,gradient,prefer=prefer,cycles=cycles)
    return basis("hinge")@d.reshape(8,6),m

PROJFILES=PROJECT+("dx_activeqp.cpp",)
@lru_cache(None)
def active_fn():
    path=SRC/"dx_activeqp.cpp"
    flags=["-O3","-std=c++17","-march=native","-fopenmp-simd","-mprefer-vector-width=512",
           "-Wall","-Wextra","-Werror","-shared","-fPIC"]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256(path.read_bytes()+str(flags).encode()).hexdigest()[:20]
    dest=root/("active"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not dest.exists():
            tmp=dest.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++",*flags,str(path),"-o",str(tmp)],check=True)
            tmp.replace(dest)
    fn=ct.CDLL(str(dest)).active_direction
    fn.restype=ct.c_int
    fn.argtypes=project_fn().argtypes
    return fn

def active_solve(worlds,preferred=0.,reserve=.16):
    A=np.ascontiguousarray(np.vstack([w["A"]for w in worlds]),dtype="d")
    b=np.ascontiguousarray(np.concatenate([w["b"]for w in worlds]),dtype="d")
    d=np.ascontiguousarray(np.mean([w["t"].mean(0)for w in worlds],0),dtype="d")
    assert A.shape==(len(b),48)and b.ndim==1 and d.shape==(48,)and b.min()>=0.
    x=np.zeros(48);stats=np.zeros(4)
    code=active_fn()(len(b),A.ctypes.data,b.ctypes.data,d.ctypes.data,reserve,preferred,80,
                     x.ctypes.data,stats.ctypes.data)
    if code:return EMPTY.copy(),0.
    margin=float(np.min(b-A@x))
    if margin<=1.e-8 or not np.isfinite(margin)or np.max(abs(x))>1.+1e-8:return EMPTY.copy(),0.
    return basis("hinge")@x.reshape(8,6),margin
