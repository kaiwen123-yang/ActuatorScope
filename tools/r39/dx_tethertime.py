"""Run a single predicted drive per request. Forecast sensor response under two possible exits."""
from concurrent.futures import ThreadPoolExecutor
from dx_direction import *
from dx_ratemetrics import coupled_source
from mx_flow import statcpu

NFL=DFILES_T+("dx_tethertime.py","dx_tether_loop.cpp")
FORECAST_FIELDS=dict(request=6,saturated=7,load=8,out_of_range=9,full=10,point_mm=11,tension=12,
                     early_speed=13,error_end_mm=14,onset=20)

@lru_cache(None)
def native_tether():
    text=coupled_source(True)+"\n"+(SRC/"dx_tether_loop.cpp").read_text()
    root=Path(mj.__file__).parent
    folder=ROOT/"kernel";folder.mkdir(exist_ok=True,parents=True)
    path=folder/("tether"+hashlib.sha256((text+mj.__version__).encode()).hexdigest()[:24]+".so")
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++","-O3","-ffp-contract=off","-std=c++17","-Wall","-Wextra","-Werror","-shared","-fPIC",
                  "-I"+str(root/"include"),"-Wl,-rpath,"+str(root),"-x","c++","-","-x","none",
                  str(root/"libmujoco.so.3.3.0"),"-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).tension
    fn.argtypes=[DBL]*4+[ct.c_int]*4+[DBL]*17
    fn.restype=ct.c_int
    return fn

def prescribed(h,positions):
    tables=[]
    for q in positions:
        points,t=run_path(h,q)
        b=np.stack([v[0]for v in t]);J=np.stack([v[1]for v in t])
        one=h.start+(points-h.q)+h.compliance*(b-h.g0)
        tables.append(np.column_stack((one,h.compliance*J)))
    return np.stack(tables)

class PullBank:
    def __init__(self,d,z,j,workers=1):
        # These values are known at the start of the pull, long before the decision.
        h=d["policy"];g=h.geo
        self.poses=family_poses(h)
        self.ctrl=plant.robot(h.mass)
        self.o=ResponseArm(g.q0,z,j,True)
        self.o.step(np.repeat(d["base"],50,0),env_for(0,len(d["base"])*50))
        self.initial=self.o.state()
        self.delay=self.o.delay+self.o.rem
        self.paths=prescribed(h,self.poses)
        self.demand=np.ascontiguousarray(h.reference[EARLIEST:END:50])
        self.buffers=[(mj.MjData(self.o.model),mj.MjData(self.ctrl))for _ in range(workers)]
        self.workers=workers;self.native=native_tether()
        self.axis=h.axis;self.center=h.center

    def propagate(self,d,k0):
        h=d["policy"];g=h.geo
        e=tether_env(d["ref"],h.axis,h.center,g,k0,10.,"normal")
        snap=tether_env(d["ref"],h.axis,h.center,g,k0,10.,"drop")
        o=self.o;o.restore(self.initial)
        o.step(np.repeat(d["issued"],50,0),e[:ACH+50])
        h.restore(d["state"])
        for stamp in range(ACH+50,EARLIEST,50):
            cmd,_,_=h.step(o.x[OBS],stamp,h.q)
            o.step(cmd,e[stamp:stamp+50])
        last,integ,prior,stop=h.snapshot()
        h.restore(d["state"])
        self.x=o.x.copy();self.prev=last;self.control=np.array([integ,prior,float(stop)])
        self.future=np.stack((e[EARLIEST:],snap[EARLIEST:]))
        return self

    def forecast(self,rows=None,pool=None,density=2,both=1):
        if rows is None:rows=np.arange(len(self.paths))
        paths=np.ascontiguousarray(self.paths[rows])
        assert paths.shape==(len(rows),58,12)
        y=np.empty((len(rows),2,28))
        o=self.o
        def addr(v):
            assert v.dtype==np.float64 and v.flags.c_contiguous
            return v.ctypes.data
        assert self.x.shape==(44,)and self.prev.shape==(6,)and self.control.shape==(3,)
        assert self.future.shape==(2,2900,16)and self.demand.shape==(58,)
        assert self.axis.shape==self.center.shape==(3,)and self.delay.shape==(6,)
        def send(w,interval):
            real,ctrl=self.buffers[w]
            i=int(interval[0]);n=len(interval)
            rc=self.native(o.model._address,real._address,self.ctrl._address,ctrl._address,o.link,density,n,both,
                     *o.addr,*[addr(v)for v in (self.x,self.prev,self.control,self.future,self.demand,paths[i:i+n],
                               self.axis,self.center,self.delay,y[i:i+n])])
            if rc:raise ArithmeticError(rc)
        if pool is None or len(rows)==1:send(0,np.arange(len(rows)))
        else:
            parts=np.array_split(np.arange(len(rows)),min(self.workers,len(rows)))
            future=[pool.submit(send,j,u)for j,u in enumerate(parts)if j]
            send(0,parts[0])
            for f in future:f.result()
        result0={k:y[:,:,i]for k,i in FORECAST_FIELDS.items()}
        result0["prepeak"]=y[:,:,:6]
        return result0

def choose_risk(y,demand):
    load=y["load"][:,0];force=y["tension"][:,0];point=y["point_mm"][:,0]
    if load[0]<LEVEL:return 0
    ok=(force>=force[0]-.20)&(point<=max(5.,point[0]+1.0))&(y["out_of_range"].max(1)==0)
    ok&=(y["early_speed"]<=y["early_speed"][0]+.1).all(1)
    score=load+.12*y["request"][:,0]+.00030*y["saturated"][:,0]
    score+=1.2*np.maximum(0.,.95-force/demand)+.006*point
    score+=.06*y["early_speed"].max(1)
    j=int(np.argmin(np.where(ok,score,np.inf)))
    return j if score[0]-score[j]>.005 else 0

def decision(d,z,m,pool=None,workers=1,sub=2):
    now=time.perf_counter
    start=now()
    bank=PullBank(d,z,m,workers)
    ready=now()
    k0=estimate_stiffness(d)
    bank.propagate(d,k0)
    alarm=bank.forecast([0],None,sub,0)
    short=now()
    # A call always checks the entire menu without early exit, even on a no-alert tape.
    table=bank.forecast(None,pool,sub,1)
    i=choose_risk(table,d["demand"])
    end=now()
    np.testing.assert_allclose(alarm["load"][0,0],table["load"][0,0],atol=1.e-12)
    return table,i,np.array([ready-start,short-ready,end-ready])*1.e3
