"""Measured-geometry local dynamics for only the virtual observer. The physical test plant is untouched."""
from dx_interval import *
from dx_phase import PhaseLaw,make_observation
from dx_streamclock import AgentStream
QO_FILES=INTERVAL_FILES+("dx_quickobs.py","dx_stepread.cpp","dx_phase.py","dx_streamclock.py",
        "mx_dxjointpulse.py","dx_jointpulse.py","dx_crossread.py","mx_dxduocpu.py",
        DIR/"dxcache/weights/done.json")
@lru_cache(None)
def quick_lib():
    text=pressure_source()+"\n"+(SRC/"dx_stepread.cpp").read_text()
    root=Path(mj.__file__).parent
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=off","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    folder=ROOT/"kernel"
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/("packet"+hashlib.sha256((text+str(flags)+mj.__version__).encode()).hexdigest()[:22]+".so")
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++",*flags,"-I"+str(root/"include"),"-Wl,-rpath,"+str(root),"-x","c++","-","-x","none",
                      str(root/"libmujoco.so.3.3.0"),"-o",str(tmp)],text=True,input=text,check=True)
            tmp.replace(path)
    lib=ct.CDLL(str(path))
    lib.step_read.argtypes=[DBL]*7+[ct.c_int,ct.c_int]
    lib.fast_reference.argtypes=[DBL,DBL,ct.c_int]+[DBL]*6
    lib.local_expansion.argtypes=[DBL,DBL,ct.c_int]+[DBL]*3
    for fn in (lib.step_read,lib.fast_reference,lib.local_expansion):fn.restype=ct.c_int
    return lib

def vector_ptr(v):
    assert v.flags.c_contiguous and v.dtype==np.float64
    return v.ctypes.data

def native_context(d,geo,last,y0,sign,strength=2.):
    q=y0[:6].copy()
    _,g,_,j,c=geo.terms(q)
    req=targets(np.arange(MSEC),c,sign,strength)
    qr=np.zeros((LC,6));bias=np.empty_like(qr);J=np.empty_like(qr)
    m=geo.model
    rc=quick_lib().fast_reference(m._address,geo.data._address,m.body("link6").id,
                  *[vector_ptr(v)for v in (plant.POINT,q,req,qr,bias,J)])
    if rc:raise ArithmeticError(("reference",rc))
    base=last+(qr-q)+COMPLIANCE*(bias-g-J*req[::50,3:4])
    return dict(q=d["q"].copy(),start=q,amp0=y0[6:].copy(),last=last.copy(),m0=d["m0"],
          center=c.copy(),request=req,nominal=c[2]-.005,qr=qr,base=base,axis=COMPLIANCE*J,map=geo.invJ(j))

class LocalDevice:
    def __init__(self,o,z,j,tolerance=.012,refresh=2,sub=2):
        self.o=o
        self.fast=quick_lib()
        self.par=model_vector(o.geo,z,j,True)
        self.max_distance=tolerance
        self.precision=sub
        self.stride=refresh
        self.bodies=[]
        for mass in (0.,1.):
            model=plant.robot(mass)
            self.bodies.append((model,mj.MjData(model),model.body("link6").id))
        self.table=np.empty(CELLS)
        self.changes=0
        self.refresh(o.x[12:18])
    def refresh(self,q):
        self.table[:6]=q
        for p,(m,d,link)in enumerate(self.bodies):
            rc=self.fast.local_expansion(m._address,d._address,link,vector_ptr(plant.POINT),
                      vector_ptr(q),vector_ptr(self.table[6+p*28*48:]))
            if rc:raise ArithmeticError(("local",rc))
        self.table[6+28*48:]-=self.table[6:6+28*48]
        self.changes+=1
    def __getattr__(self,n):return getattr(self.o,n)
    def step(self,u,e):
        # Only the fields required by the nominal observer and timing tests are populated.
        assert e.shape==(50,16)and u.shape==(6,)
        o=self.o
        u=np.ascontiguousarray(u,dtype="d")
        q=np.ascontiguousarray(e,dtype="d")
        log=np.zeros((50,92))
        rc=self.fast.step_read(*[vector_ptr(a)for a in (self.par,self.table,o.prev,u,q,o.x,log)],
                            self.precision,self.stride)
        if rc:raise ArithmeticError(("fast readout",rc))
        o.prev=u.copy();o.old[:]=u
        return log

class LocalObserver(SplitObserver):
    def __init__(self,tr,z,j,tolerance=.012,refresh=2,sub=2):
        super().__init__(tr,z,j)
        a=self.filter.obs
        a.device=LocalDevice(a.device,z,j,tolerance,refresh,sub)
    def read(self,k,y,last,integral):
        # The anchor depends only on the current measurement, never on a candidate future path.
        o=self.filter.obs.device
        if np.max(abs(y[:6]-o.table[:6]))>o.max_distance:o.refresh(y[:6])
        return super().read(k,y,last,integral)

def compare_virtual(seed,i,sub=2,tol=.012,refresh=2):
    tr=trial(seed,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
    z,j=calibrate(tr);g=tr["geo"]
    c=Delayed(tr,z,j,"static",None,BASE_GAINS)
    view=dict(geo=g,tape=tr["tape"],ref=tr["ref"])
    q=SplitObserver(view,z,j);b=LocalObserver(view,z,j,tol,refresh,sub)
    o=tr["sim"];o.restore(tr["initial"])
    sign=float(np.random.default_rng([seed,i,381]).choice([-1.,1.]))
    quick=quick_lib()
    start=time.perf_counter()
    ref=native_context(tr["d"],g,tr["tape"][-1],o.x[OBS]+tr["noise"][0],sign)
    seconds=(time.perf_counter()-start)*1.e3
    ctrl=max(abs(ref[k]-tr["ref"][k]).max()for k in ("base","axis","qr"))
    initial=abs(anchor(b.filter.obs.device.table[:6])-b.filter.obs.device.table).max()
    data=[]
    for k in range(LC):
        y=o.x[OBS]+tr["noise"][k]
        begin=time.perf_counter()
        a=q.read(k,y,c.last,c.integral)
        t=time.perf_counter()
        v=b.read(k,y,c.last,c.integral)
        end=time.perf_counter()
        data.append([abs(a["base"][0]-v["base"][0]),abs(a["base"][8:14]-v["base"][8:14]).max(),
                     abs(a["split"]-v["split"]).max(),(t-begin)*1.e3,(end-t)*1.e3])
        u,_,_=c.act(k,y)
        o.step(u,tr["real"][50*k:50*k+50])
    return np.r_[ctrl,initial,seconds,b.filter.obs.device.changes],np.array(data)
