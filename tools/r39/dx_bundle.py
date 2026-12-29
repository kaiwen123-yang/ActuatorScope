"""Versioned extension to DX3 for response supervision and non-smooth constraints.

48: retain a separate (peak value, directional derivative) for every 10-ms interval.
56: differentiate the next sensor, velocity, transmitted torque and within-period peak.
Only simulation teachers use the last three targets.
"""
from dx_online import *
BFILES=OBSFILES+("dx_bundle.py",)
def more_source():
    text=CODEFILE.read_text()
    def splice(key,value):
        nonlocal text
        assert text.count(key)==1,key
        text=text.replace(key,value)
    splice("int response(","int bundle(")
    splice("int horizon=0,index=0;","""int horizon=0,index=0;
    constexpr int D=(K==56?49:48);
    const int span=(K==56?50:10);
    // Weight and derivatives for independent constraints, no alias with integrated costs.
    double* group=nullptr;
    if constexpr(K==48)group=history;
    if constexpr(K==56)group=history+ticks*12*49;""")
    splice("v.apply(p,r,z,ue,a,vx);","""v.apply(p,r,z,ue,a,vx);
                        if(n>=start && group){
                            double* w=group+((ms-start*50)/span)*12*(D+1);
                            for(int l=0;l<12;++l){
                                double val=l<6?z[24+l]:a.torque[l-6];
                                double* dest=w+l*(D+1);
                                if(abs(val)>dest[0]){
                                    dest[0]=abs(val);
                                    const auto* src=l<6?vx[24+l]:v.tm[l-6];
                                    for(int i=0;i<D;++i)dest[i+1]=sign(val)*src[i];
                                }
                            }
                        }""")
    splice("std::copy(u,u+6,prev);","""std::copy(u,u+6,prev);
        if constexpr(K==56)if(n>=start){
            double* more=group+(ticks-start)*12*50+(n-start)*12*50;
            V tau;shaft(p,state,tau);
            for(int j=0;j<6;++j){
                double* w=more+j*50;
                double* t=more+(6+j)*50;
                w[0]=state[18+j];t[0]=tau[j];
                for(int l=0;l<49;++l){
                    w[l+1]=v.x[18+j][l];
                    t[l+1]=p.k[j]*(v.x[j][l]-v.x[12+j][l])+p.d[j]*(v.x[6+j][l]-v.x[18+j][l]);
                }
                t[7+j+1]+=state[6+j]-state[18+j];
            }
        }""")
    return text

@lru_cache(None)
def bundlefn():
    text=more_source()
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    key=hashlib.sha256((text+str(flags)).encode()).hexdigest()[:22]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    path=root/("bundle"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).bundle
    fn.argtypes=library_fast().argtypes
    fn.restype=ct.c_int
    return fn

def run_native(par,co,plan,start,snapshot,job,target=None,sub=2,refresh=5):
    assert job in (48,56)
    n=len(plan);b=n-start
    assert b>0 and start>=0 and plan.shape==(n,13)
    assert co.shape==(n,CELLS)and par.shape==(109,)
    if job==48:assert b>11 and target.shape==(b*50,3)
    else:assert target is None
    if snapshot is None:snapshot=reset(par)
    x,u=[np.copy(a,order="C")for a in snapshot]
    assert x.shape==(42,)and u.shape==(6,)
    y=np.empty((n,12))
    cmd=np.empty((n,6))
    if job==48:
        score=np.empty((3,25))
        J=np.empty((3,25,48))
        other=np.zeros((b*5,12,49))
    else:
        score=J=None
        other=np.zeros(n*12*49+2*b*12*50)
    def addr(a):
        if a is None:return None
        assert a.dtype==np.float64 and a.flags.c_contiguous
        return a.ctypes.data
    rc=bundlefn()(job,addr(par),addr(co),addr(plan),n,start,sub,refresh,
                  *[addr(a)for a in (x,u,target,None,y,score,J,other,cmd)])
    if rc:raise ArithmeticError("native response rejected code "+str(rc))
    if job==48:return score,J,other
    H=other[:n*12*49].reshape(n,12,49)
    peak,hidden=other[n*12*49:].reshape(2,b,12,50)
    out=np.concatenate([y[start:],hidden[:,:,0],peak[:,:,0]],1)
    tang=np.concatenate([H[start:],hidden[:,:,1:],peak[:,:,1:]],1)
    return out,tang*STEP_COLS

def response(d,co,z,j,v,fb=.18,h=4,geo=None):
    # Last packet at t=700. First affected interval t=750..800. No future observations.
    assert 0<h<=L
    par=params(d["q"],z,j,geo)
    plan=np.vstack([schedule_open(d["u"][:P]),next_law(d,v,fb)[:h+1]])
    values,jac=run_native(par,co[:P+1+h],plan,P+1,None,56)
    jac[:,:,SIZE[j]:]=0.
    return values,jac

def peak_bundle(d,co,par,snap,fb=.18,change=ZERO8,refresh=5):
    return run_native(par,co[P:],next_law(d,change,fb),1,snap,48,target=d["xyz"],refresh=refresh)
