"""DX offline arm families. The registered MX equations are unchanged.

Expose filtered reference, friction memory and the attached sphere reaction only
to the data generator. No device code, downloads or firmware credentials.
"""
import numpy as np
from mx_core import *
from mx_flow import Task,verify,verify_graph,dep,result

ROOT=DIR/"dx_aux"
FILES=tuple(source_files())+("dx_plant.py",)
CLASSES=("nominal","affine","lag","memory","rate","switch","play")
NOISE=np.repeat([1.e-4,.010],6)
BASE=plant.DELAY_MS

def source():
    # Contextual single replacements intentionally fail if the frozen host equations change.
    text=(SRC/"mx_step.cpp").read_text()
    def splice(old,new):
        nonlocal text
        assert text.count(old)==1,old
        text=text.replace(old,new)
    splice("int mx_step(","int dx_step(")
    splice("int S=32, T=75", "int S=44, T=92")
    splice("std::copy(z,z+S,o);","std::copy(z,z+32,o);std::copy(z+32,z+44,o+75);")
    splice("const double dt=.001/sub;", """const double dt=.001/sub;
    const double *hz=par+60,*drag=par+66,*length=par+72,*speed=par+78,
                 *dead=par+84,*asym=par+90;
    const double mass=par[96];""")
    splice("const double req=g0[j]+kp[j]*(a0[j]+command[6*t+j]-q0[j]-z[j])-kd[j]*va;", """
                const double target=command[6*t+j];
                double control=target;
                // Command shaping sees only packets AFTER their actual per-axis arrival.
                dz[32+j]=0.;
                if(hz[j]>0.) {
                    control=z[32+j];
                    const double drift=target-control;
                    double ds=hz[j]*drift;
                    if(dead[j]>0.) ds=hz[j]*std::copysign(positive(std::abs(drift)-dead[j]),drift);
                    if(speed[j]>0.) ds=std::clamp(ds,-speed[j],speed[j]);
                    if(asym[j]>0.) ds*=1.+asym[j]*std::tanh(ds*5.);
                    dz[32+j]=ds;
                }
                // Separated rotor friction. For nonnegative drag and positive memory length,
                // d(0.5*drag*length*b^2)/dt = drag*b*va - drag*abs(va)*b^2.
                const double b=z[38+j];
                dz[38+j]=length[j]>0.?(va-std::abs(va)*b)/length[j]:0.;
                const double loss=drag[j]*(length[j]>0.?b:std::tanh(va/.065));
                const double mult=e[14]==0.?1.:e[14];
                const double req=g0[j]+mult*kp[j]*(a0[j]+control-q0[j]-z[j])-kd[j]*va;""")
    splice("(kt[j]*i-ba[j]*va-tau)/inertia[j]","(kt[j]*i-ba[j]*va-tau-loss)/inertia[j]")
    splice("mj_solveM(m,d,dz+18,rhsq,1);", """mj_solveM(m,d,dz+18,rhsq,1);
            if(store) {
                // The nominal attached body centre in p11_arm_sim is the fixed gripper TCP.
                double L[18],Ld[18],pointmass[3],vpoint[3]={},shift[3];
                for(int a=0;a<3;++a) pointmass[a]=tip[a]-.035*R[3*a];
                mj_jac(m,d,L,nullptr,pointmass,link);
                mj_jacDot(m,d,Ld,nullptr,pointmass,link);
                // In pinned MJ 3.3 the point argument is differentiated at a fixed
                // world coordinate. The body-attached point itself moves by J*v.
                for(int a=0;a<3;++a)for(int j=0;j<6;++j)vpoint[a]+=L[6*a+j]*z[18+j];
                for(int j=0;j<6;++j){
                    mju_cross(shift,d->xaxis+3*j,vpoint);
                    for(int a=0;a<3;++a)Ld[6*a+j]+=shift[a];
                }
                for(int a=0;a<3;++a){
                    double acc=0.;
                    for(int j=0;j<6;++j)acc+=L[6*a+j]*dz[18+j]+Ld[6*a+j]*z[18+j];
                    o[87+a]=-mass*(acc+(a==2?9.81:0.));
                }
                o[90]=pointmass[2];
                o[91]=0.;
                for(int j=0;j<6;++j)o[91]+=L[12+j]*z[18+j];
            }""")
    return text

@lru_cache(None)
def kernel():
    root=Path(mj.__file__).parent
    key=hashlib.sha256((source()+mj.__version__).encode()).hexdigest()[:24]
    folder=ROOT/"kernel"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(key+".so")
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++","-O3","-ffp-contract=off","-std=c++17","-Werror","-Wall","-Wextra","-shared","-fPIC",
                    "-I"+str(root/"include"),"-Wl,-rpath,"+str(root),"-x","c++","-","-x","none",
                    str(root/"libmujoco.so.3.3.0"),"-o",str(tmp)],input=source(),text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).dx_step
    fn.argtypes=[ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p]*11
    fn.restype=ct.c_int
    return fn

def draw(seed,i):
    rng=np.random.default_rng([seed,i,371])
    q,_,delta=plant.sample(seed,i)
    return q,delta,float(rng.uniform(.18,.60))

def program(seed,i,family):
    if family not in CLASSES:raise ValueError(family)
    rng=np.random.default_rng([seed,i,380])
    o=rng.uniform(-1.,1.,(9,6))
    kd=1.+.13*o[0];rate=1.+.24*o[1]
    delay=BASE+np.floor(2.5*(1+o[2])).astype(int)
    hz=115.+53.*o[3]
    drag=(1.+.45*o[4])*np.array([.052,.085,.074,.020,.020,.009])
    length=.003+.0014*o[5]
    speed=1.15+.45*o[6]
    dead=.0011+.00045*o[7]
    asym=.25+.10*o[8]
    p=np.zeros((8,6));p[0]=1.;p[1]=1.
    if family!="nominal":p[:2]=kd,rate
    else:delay=BASE.copy()
    if family in ("lag","memory","rate","switch","play"):p[2]=hz
    if family in ("memory","rate","switch","play"):p[3:5]=drag,length
    if family in ("rate","play"):p[5]=speed
    if family=="play":p[6:8]=dead,asym
    return p,delay

def environment(n,family,transition=900,ratio=.78):
    e=env_for(0,n)
    if family=="switch":e[transition:,14]=ratio
    return e

class Device(Arm):
    def __init__(self,q0,delta,mass,profile=None,sub=2):
        p,d=program(0,0,"nominal")if profile is None else profile
        assert p.shape==(8,6) and np.isfinite(p).all()
        super().__init__(q0,delta,mass,sub,d)
        self.fn=kernel()
        self.args[0][6:8]*=p[:2]
        self.args[0]=np.ascontiguousarray(np.r_[self.args[0].ravel(),p[2:].ravel(),mass],dtype="d")
        assert len(self.args[0])==97
        self.addr=[v.ctypes.data for v in self.args]
        self.x=np.r_[self.x,q0,np.zeros(6)]

    def step(self,command,env):
        e=np.ascontiguousarray(env,dtype="d")
        n=len(e);u=np.asarray(command,dtype="d")
        if u.shape==(6,):u=np.broadcast_to(u,(n,6))
        if n<=0 or e.shape!=(n,16) or u.shape!=(n,6) or self.x.shape!=(44,) or self.x.dtype!=np.float64:
            raise ValueError("DX input")
        if not np.isfinite(e).all() or not np.isfinite(u).all():raise ValueError("nonfinite")
        tape=np.concatenate((self.old,u))
        idx=np.arange(len(self.old),len(tape))[:,None]-self.delay
        effective=np.ascontiguousarray(tape[idx,self.index])
        self.old[:]=tape[n:]
        out=np.empty((n,92))
        rc=self.fn(self.model._address,self.data._address,n,self.sub,self.link,
                   *self.addr,effective.ctypes.data,e.ctypes.data,self.x.ctypes.data,out.ctypes.data)
        if rc or not np.isfinite(out).all():raise ValueError(("integration",rc))
        return out

def case(seed,i,family,sub=2):
    q,d,m=draw(seed,i)
    return Device(q,d,m,program(seed,i,family),sub)

def test(seed,i):
    q,d,m=draw(seed,i)
    steps=np.arange(230)
    tape=q+.006*np.sin(.030*steps[:,None]+np.arange(6))
    a=Arm(q,d,m)
    e=environment(len(tape),"nominal")
    x=a.step(tape,e)
    err=[]
    for family in CLASSES:
        obj=case(seed,i,family)
        start=obj.state()
        z=obj.step(tape,e)
        obj.restore(start)
        y=np.concatenate([obj.step(tape[lo:hi],e[lo:hi]) for lo,hi in ((0,2),(2,115),(115,len(tape)))])
        np.testing.assert_array_equal(y,z)
        if family=="nominal":np.testing.assert_allclose(x,z[:,:75],rtol=0.,atol=2.e-11)
        later=tape.copy();later[120:,3]+=.006
        obj.restore(start);change=obj.step(later,e)
        split=120+int(obj.delay[3])
        np.testing.assert_array_equal(change[:split],z[:split])
        np.testing.assert_array_equal(change[split,:30],z[split,:30])
        assert abs(z[:,81:87]).max()<=1.0001
        # Independent derivative of the centre vertical velocity at interior smooth times.
        pick=np.arange(32,115)
        fd=(z[pick-2,91]-8*z[pick-1,91]+8*z[pick+1,91]-z[pick+2,91])/.012
        err.append(float(abs(z[pick,89]+m*(9.81+fd)).max()))
        assert max(err)<.005,(i,family,err)
    obj=case(seed,i,"switch")
    e2=environment(len(tape),"switch",113)
    y=obj.step(tape,e2);obj.restore(case(seed,i,"memory").state())
    z=obj.step(tape,e)
    np.testing.assert_array_equal(y[:113],z[:113])
    return [max(err),float(abs(y[130:,:30]-z[130:,:30]).max())]
