"""Fast contact linearization through actual feedback; independent evaluation uses nonlinear MuJoCo."""
from dx_contactbelief import *
PF_FILES=SFITFILES+("dx_pressfast.py","dx_contact_step.cpp")
def pressure_source():
    s=rate_source()
    # Preserve only the already-tested mechanical blocks, command queue and derivative update.
    s=s[:s.index("    void store(")]+"};\n"
    ctl=(SRC/"dx_contact_step.cpp").read_text()
    r=ctl[:ctl.index("struct Empirical")]
    e=ctl[ctl.index("struct Empirical"):ctl.index("inline Empirical applied_force")]
    ctl=r+ctl[ctl.index("inline Empirical applied_force"):]
    def add(key,rule):
        nonlocal s
        assert s.count(key)==1,key
        s=s.replace(key,rule)
    add("V b,qc,wc,dm;","V b,qc,wc,dm,gravity; A hz,gravq,additional,unitq; V unitg0;")
    add("if(!inverse(M,inv))return false;","""if(!inverse(M,inv))return false;
        int jbase=7;
        for(int a=0;a<6;++a){
            gravity[a]=val[36+a];unitg0[a]=unit[36+a];
            for(int b=0;b<6;++b){gravq[a][b]=slope[b][36+a];unitq[a][b]=unitg[b][36+a];}
            for(int b=a;b<6;++b,++jbase)hz[a][b]=hz[b][a]=p[jbase*F+44];
        }""")
    add("for(int i=0;i<6;++i)acc[i]=product(inv[i],rhs);","""V aF;
        for(int i=0;i<6;++i){acc[i]=product(inv[i],rhs);aF[i]=product(inv[i],J[2]);}
        for(int i=0;i<6;++i)for(int j=0;j<6;++j)
            additional[i][j]=hz[i][j]-product(slope[j]+6*i,aF);""")
    add("inline void rhs(",e+"\ninline void rhs(")
    add("double* dx,Tape& a){","double* dx,Tape& a,const Empirical& contact){")
    add("r.step(a.torque,x,dx+18);","""V net;
    for(int j=0;j<6;++j)net[j]=a.torque[j]+contact.lever[j]*contact.f;
    r.step(net,x,dx+18);""")
    add("Row x[H],mid[H],dx[H]","Row press,x[H],mid[H],dx[H]")
    add("const Tape& a,const Row* v){","const Tape& a,const Row* v,const Empirical& contact){")
    add("alignas(64) Row rhsq[6];","""alignas(64) Row rhsq[6];
        for(int l=0;l<K;++l){
            double f=0.;
            for(int j=0;j<6;++j)f+=contact.g[j]*v[12+j][l]+contact.gw[j]*v[18+j][l];
            press[l]=f;
        }""")
    add("double u=tm[i][l];","double u=tm[i][l]+contact.lever[i]*press[l];")
    add("u+=r.Aq[i][j]*v[j+12][l]+r.Aw[i][j]*v[j+18][l];",
        "u+=(r.Aq[i][j]+contact.f*r.additional[i][j])*v[j+12][l]+r.Aw[i][j]*v[j+18][l];")
    return s+ctl

@lru_cache(None)
def pressfn():
    text=pressure_source()
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    path=root/("press"+hashlib.sha256((text+str(flags)).encode()).hexdigest()[:22]+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).touchsolve
    fn.argtypes=[DBL]*9+[ct.c_double,ct.c_int,ct.c_int]+[DBL]*4
    fn.restype=ct.c_int
    return fn

def press_geo(ref):
    indices=np.array([20,32,43,52,60])
    rows=np.stack([anchor(ref["qr"][i])for i in indices])
    k=np.argmin(abs(indices-np.arange(EDIT,LC)[:,None]),axis=1)
    return np.ascontiguousarray(rows[k])

def snapshot(o):
    return np.concatenate((o.x[:30],o.x[32:44])).astype("d")

def exact_motor(o):
    v=o.args[0]
    return np.r_[v[:78],o.delay,o.geo.model.dof_damping,o.geo.q0,o.a0,o.geo.g0,v[96],v[78:96],1.]

def press_forward(packet,co,p,x,material,a=QBASE,sub=2,refresh=3,tangent=False,trace=False,noises=None):
    assert material.shape==(7,)and p.shape==(128,)and x.shape==(42,)and a.shape==(REMAIN,6)
    assert co.shape==(REMAIN,CELLS)
    ref=packet["ref"]
    u=np.column_stack((ref["base"][EDIT:]+a,ref["axis"][EDIT:]))
    if noises is None:noises=np.zeros((44,12))
    assert noises.shape==(44,12)and np.isfinite(noises).all()
    ctrl=np.r_[NORMAL_GAIN,.20,ref["map"][:,:2].ravel(),packet["m"],noises.ravel()]
    assert u.shape==(44,12)and ctrl.shape==(543,)and ref["request"].shape==(3200,4)
    out=np.zeros(31)
    jac=np.zeros((30,48))if tangent else None
    peak=np.zeros((220,13,49))if tangent else None
    log=np.zeros((2200,32))if trace else None
    def ptr(t):
        if t is None:return None
        assert t.dtype==np.float64 and t.flags.c_contiguous
        return t.ctypes.data
    rc=pressfn()(*[ptr(v)for v in (p,material,ctrl,co,ref["request"][EDIT*50:],u,CURVES,packet["tape"][-1],x)],
                 packet["integ"],sub,refresh,ptr(out),ptr(jac),ptr(peak),ptr(log))
    if rc:raise ArithmeticError(rc)
    if not np.isfinite(out).all():raise ArithmeticError("nonfinite controller")
    return dict(y=out,g=jac,peak=peak,trace=log)

def test_contact(seed,i,material):
    tr=trial(seed,i,C_DRIVER[i%3],material)
    z,j=calibrate(tr)
    d,s,past=prefix_hold(tr,z,j)
    co=press_geo(tr["ref"])
    o=tr["sim"]
    p=exact_motor(o);x=snapshot(o)
    mat=tr["real"][0,2:9]
    v,c=continue_pressure(d,o,s,tr["real"][1000:MSEC])
    y=outcome(v,d["ref"])
    fast=press_forward(d,co,p,x,mat,tangent=True,trace=True)
    assert np.max(abs(press_forward(d,co,p,x,mat)["y"]-fast["y"]))<1.e-10
    scale=1.e-7
    u=np.random.default_rng([seed,i]).uniform(-1.,1.,(8,6))
    inc=scale*(CURVES@u)
    f=lambda v:press_forward(d,co,p,x,mat,a=v)["y"]
    fd=(f(inc)-f(-inc))[:30]/(2.*scale)
    g=fast["g"]@u.ravel()
    def ratio(j):return np.linalg.norm(fd[j]-g[j])/max(1.e-9,np.linalg.norm(fd[j]))
    return dict(cost=abs(y-fast["y"]),max_press=abs(fast["trace"][:,0]-v[:,50]).max(),
          cmd=abs(fast["trace"][::50,6:12]-c).max(),errors=np.array([ratio(slice(0,2)),ratio(slice(2,4)),
             ratio(slice(6,18)),ratio(slice(18,30))]))
