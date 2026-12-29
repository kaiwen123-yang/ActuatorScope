"""One-packet-late, multi-interval arm-and-contact simulator with directional derivatives.
The measured plant remains the independent MuJoCo implementation. No external controller access.
"""
from dx_contactplan import *
from dx_duocontrol import BASE_GAINS
from dx_servo import Delayed,SFILES,integrate_servo
HORIZON_FILES=PPLAN+SFILES+("dx_horizon.py","dx_duocontrol.py","dx_duocpu.py","dx_split.py","dx_duet.py")
STARTS=(10,15,20)

def horizon_source(first):
    assert first in STARTS
    n=LC-first
    s=pressure_source()
    def splice(a,b,count=1):
        nonlocal s
        if s.count(a)!=count:raise AssertionError((a,s.count(a)))
        s=s.replace(a,b)
    splice("noise[44][12]",f"noise[{n}][12]")
    splice("n<44;++n",f"n<{n};++n")
    splice("const bool hold=n<34;",f"const bool hold=n<{54-first};")
    splice("const double n=(k==1||k==3)?1300.:2200.;",f"const double n=(k==1||k==3)?1300.:{n*50}.;")
    lo=1000-50*first
    splice("if(time<1300)",f"if(time>={lo} && time<{lo+1300})",2)
    splice("if(time>=1900 &&",f"if(time>={2900-first*50} &&")
    splice("    PressureMoments sums;","""    PressureMoments sums;
    double carry[6]={};
    alignas(64) double transmitted[6][48]={};""")
    left=s.index("            const double raw=policy[j]+")
    right=s.index("        for(int m=0;m<50;++m){",left)
    replacement="""            // The packet just observed is allowed to affect u_(k+1) only.
            // u_k was previously committed, plus a correction on the preprogrammed tape.
            const double raw=policy[j]+carry[j];
            const double clip1=std::clamp(raw,prev[j]-.025,prev[j]+.025);
            u[j]=std::clamp(clip1,p.origin[j]-.12,p.origin[j]+.12);
            if constexpr(K){
                std::copy(v.u[j],v.u[j]+K,v.past[j]);
                if(u[j]!=clip1)setzero(v.u[j],K);
                else if(clip1==raw){
                    std::copy(transmitted[j],transmitted[j]+K,v.u[j]);
                    for(int h=0;h<8;++h)v.u[j][6*h+j]+=basis[n*8+h];
                }
            }
            if(n+1<STEPS_TOTAL){
                carry[j]=I*policy[18+j]+a0*(goal[0]-r.tip[0]-product(r.J[0],noise))
                                       +a1*(goal[1]-r.tip[1]-product(r.J[1],noise));
                if constexpr(K){
                    for(int l=0;l<K;++l){
                        double y=dI[l]*policy[j+18];
                        for(int s=0;s<6;++s)y-=(a0*r.J[0][s]+a1*r.J[1][s])*v.x[12+s][l];
                        transmitted[j][l]=y;
                    }
                }
            }
        }
""".replace("STEPS_TOTAL",str(n))
    s=s[:left]+replacement+s[right:]
    # Preserve the first 32 columns and append feature Jacobians for an auditable quadratic model.
    splice("std::copy(x+12,x+18,a+24);","""std::copy(x+12,x+18,a+24);
                            if constexpr(K){
                                double* h=log+SAMPLES*32+time*15*K;
                                std::copy(v.press,v.press+K,h);
                                for(int l=0;l<K;++l){
                                    for(int dim=0;dim<2;++dim){
                                        double dxy=0.;
                                        for(int a1=0;a1<6;++a1)dxy+=1000.*r.J[dim][a1]*q[a1+12][l];
                                        h[(1+dim)*K+l]=dxy;
                                    }
                                    for(int a1=0;a1<6;++a1){
                                        h[(3+a1)*K+l]=q[24+a1][l];
                                        h[(9+a1)*K+l]=v.tm[a1][l];
                                    }
                                }
                            }""".replace("SAMPLES",str(n*50)))
    return s
@lru_cache(None)
def horizon_fn(first):
    body=horizon_source(first)
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    p=root/("lagged"+hashlib.sha256((body+str(flags)).encode()).hexdigest()[:22]+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not p.exists():
            tmp=p.with_suffix(".temp"+str(os.getpid()))
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=body,text=True,check=True)
            tmp.replace(p)
    fn=ct.CDLL(str(p)).touchsolve
    fn.argtypes=[DBL]*9+[ct.c_double,ct.c_int,ct.c_int]+[DBL]*4
    fn.restype=ct.c_int
    return fn

def temporal_basis(first):
    edges=(np.array([10,13,17,21,28,38,45,52,59])if first==10 else
           np.array([15,18,21,25,31,39,46,52,59])if first==15 else
           np.array([20,23,27,32,38,43,47,52,59]))
    return np.ascontiguousarray(np.column_stack([np.interp(np.arange(first,LC),edges,b)
                              for b in np.eye(9)[:8]]))

def expansion_by_stamp(ref,first):
    ix=np.unique(np.r_[first,np.arange(first,LC,5),LC-1])
    table=np.stack([anchor(ref["qr"][j])for j in ix])
    idx=np.argmin(abs(ix-np.arange(first,LC)[:,None]),axis=1)
    return np.ascontiguousarray(table[idx])

def forecast_horizon(packet,par,initial,mat,noise=None,basis=None):
    first=packet["start"]
    n=LC-first
    ref=packet["ref"]
    plan=np.column_stack((packet["preview"][first-1:-1],ref["axis"][first:]))
    plan[0,:6]=packet["next"]
    if noise is None:noise=np.zeros((n,12))
    assert noise.shape==(n,12)
    control=np.r_[BASE_GAINS[1],BASE_GAINS[2],ref["map"][:,:2].ravel(),packet["mass"],noise.ravel()]
    if basis is None:basis=temporal_basis(first)
    assert mat.shape==(7,)and par.shape==(128,)and initial.shape==(42,)
    assert plan.shape==(n,12)and basis.shape==(n,8)and control.shape==(15+n*12,)
    assert packet["co"].shape==(n,CELLS)
    return dict(fn=horizon_fn(first),n=n,first=first,basis=basis,plan=plan,
             inputs=(par,mat,control,packet["co"],ref["request"][first*50:],packet["last"],initial),
             integral=packet["I"])

def replay_horizon(model,delta=None,tangent=False,trace=False,sub=2,refresh=3):
    n=model["n"];count=50*n
    plan=model["plan"]
    if delta is not None:
        assert delta.shape==(n,6)
        plan=plan.copy();plan[:,:6]+=delta
    p,m,c,co,goal,last,state=model["inputs"]
    def ptr(x):
        if x is None:return None
        assert x.dtype==np.float64 and x.flags.c_contiguous
        return x.ctypes.data
    value=np.zeros(31)
    gradient=np.zeros((30,48))if tangent else None
    peak=np.zeros((5*n,13,49))if tangent else None
    raw=np.zeros(count*(32+15*48*int(tangent)))if trace else None
    rc=model["fn"](*[ptr(t)for t in (p,m,c,co,goal,plan,model["basis"],last,state)],
                model["integral"],sub,refresh,ptr(value),ptr(gradient),ptr(peak),ptr(raw))
    if rc or not np.isfinite(value).all():raise ArithmeticError(("delayed kernel",rc))
    log=raw[:count*32].reshape(count,32)if trace else None
    jac=raw[count*32:].reshape(count,15,48)if trace and tangent else None
    return dict(y=value,g=gradient,peak=peak,history=log,series=jac)
