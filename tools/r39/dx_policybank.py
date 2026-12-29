"""Runtime model of the contact candidates, independent of the posterior neural correction."""
from concurrent.futures import ThreadPoolExecutor
from dx_forkforce import *
from dx_ratemetrics import coupled_source

BFILE=FORKFILES+("dx_policybank.py","dx_lawroll.cpp")
def branch_code():
    s=coupled_source(True)
    key="F=depth>0?positive(e[3]*depth-e[4]*v[2]):0;"
    assert s.count(key)==1
    s=s.replace(key,"F=depth>0?positive(e[3]*depth*(1.+e[5]*depth/.003)-e[4]*v[2]):0;")
    return s+"\n"+(SRC/"dx_lawroll.cpp").read_text()

@lru_cache(None)
def bankfn():
    body=branch_code()
    root=Path(mj.__file__).parent
    folder=ROOT/"kernel"
    folder.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256((body+mj.__version__).encode()).hexdigest()[:24]
    path=folder/("menu"+key+".so")
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++","-O3","-ffp-contract=off","-std=c++17","-Werror","-Wall","-Wextra","-shared","-fPIC",
                    "-I"+str(root/"include"),"-Wl,-rpath,"+str(root),"-x","c++","-","-x","none",
                    str(root/"libmujoco.so.3.3.0"),"-o",str(tmp)],input=body,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).feedback_bank
    fn.argtypes=[DBL,DBL]+[ct.c_int]*4+[DBL]*16+[ct.c_double,DBL]
    fn.restype=ct.c_int
    return fn

def surface_context(signals,k,ref,p):
    h,w,f=np.stack(signals).T
    a=envelope_fit(ref["nominal"],h,w,f,"observer_pair")
    q=a["model"]
    header=np.r_[1.e3*(q[0]-ref["nominal"]),q[1]/1000.,q[2]/10.,q[3],
                 a["spread"]/np.array([.001,400.,6.,.4]),a["active"]/14.]
    future=ref["request"][(k+1)*50:(k+5)*50:50]
    g=np.column_stack(((future[:,:3]-p)*100.,future[:,3]*.5))
    return q,np.r_[header,g.ravel()]

class Bank:
    def __init__(self,observation,ref,workers=1,sub=2):
        self.observation=observation
        self.o=observation.filter.obs
        self.workers=workers
        self.states=[mj.MjData(self.o.model)for _ in range(workers)]
        self.mapping=np.ascontiguousarray(ref["map"][:,:2])
        self.ref=ref
        self.delay=np.asarray(self.o.delay+self.o.rem,dtype="d")
        self.sub=sub
        assert len(self.o.args)==7 and self.o.args[0].shape==(97,)and self.o.x.shape==(44,)
        self.kernel=bankfn()
        self.parts=[q for q in np.array_split(np.arange(M_N),workers)if len(q)]

    def branch(self,k,last,integral,params,pool=None):
        ref=self.ref
        env=environments(params,250)
        o=self.o
        prev=o.state();old=o.fn
        try:
            o.fn=predicted_contact()
            o.step(last,env[:50])
            x=o.x.copy()
        finally:
            o.restore(prev);o.fn=old
        u=k+1
        target=ref["request"][u*50:(u+4)*50]
        plan=ref["base"][u:u+4];axis=ref["axis"][u:u+4]
        assert target.shape==(200,4)and plan.shape==axis.shape==(4,6)
        assert self.mapping.shape==(6,2)and last.shape==(6,)and x.shape==(44,)and u+4<=LC
        assert self.delay.shape==(6,)and self.delay.min()>=0. and self.delay.max()<25.
        result0=np.empty((M_N,DIM_F))
        def ptr(t):
            assert t.dtype==np.float64 and t.flags.c_contiguous
            return t.ctypes.data
        args=[ptr(t)for t in (x,last,env[50:],target,plan,axis,self.mapping,self.delay)]
        def call(j):
            part=self.parts[j];first=int(part[0])
            size=len(part)
            action=MENU[first:first+size]
            y=result0[first:first+size]
            assert action.shape==(size,2)and y.shape==(size,29)
            rc=self.kernel(o.model._address,self.states[j]._address,o.link,self.sub,size,u,*o.addr,
                          *args,ptr(action),float(integral),ptr(y))
            if rc:raise ArithmeticError("pressure bank "+str(rc))
        if pool is None:
            for j in range(len(self.parts)):call(j)
        else:
            futures=[pool.submit(call,j)for j in range(1,len(self.parts))]
            call(0)
            for r in futures:r.result()
        return result0

def parity(seed,i,pool):
    nets=get_contact_models();tr=trial(seed,i,C_DRIVER[i%4],PHASES[i%3])
    params,j=calibrate(tr);g=tr["geo"];ref=tr["ref"]
    e=Observer(tr,params,j);o=tr["sim"]
    readout=DirectNet("observer_pair",nets["observer_pair"])
    weighted=e.filter.weight,e.filter.data
    single=Bank(e,ref);multi=Bank(e,ref,4)
    u=ref["last"];I=0.;meas=[];rows=[]
    for k in range(LC):
        y=o.x[OBS]+tr["noise"][k]
        v,z,w=features_frame(readout,e,g,k,y,u,I)
        f,p=static_force(g,weighted,e.m,y)
        u,I,_=next_forces(ref,k,p,f,I,u,0)
        meas.append([p[2],w,z[0]])
        if k in FORK_TICKS:
            q,ctx=surface_context(meas,k,ref,p)
            t=time.perf_counter()
            a=single.branch(k,u,I,q)
            s=time.perf_counter()
            b=multi.branch(k,u,I,q,pool)
            h=time.perf_counter()
            meta,r=model_branches(e,meas,k,u,I,ref,weighted)
            assert np.allclose(meta,ctx[:9],atol=1.e-10)
            np.testing.assert_array_equal(a,b)
            rows.append([abs(a-r).max(),(s-t)*1.e3,(h-s)*1.e3])
        o.step(u,tr["real"][k*50:(k+1)*50])
    return np.stack(rows)
