"""Profile the state-dependent rate law against nuisance re-identification.

K=71 directions: 67 static coordinates plus 4 hidden features evaluated on every step.
Same local state and action chronology as the signed shaper bank.
"""
from dx_shift import *
from dx_ratemetrics import ResponseArm,coupled_source
import re

SD=np.array([.28,.25,.20,.16])
COLS=np.r_[COLUMNS,SD]
DYNFILES=SHIFTF+("dx_dynamic.py","dx_statecell.h")
def extension():
    return (SRC/"dx_statecell.h").read_text()

def dynamic_source():
    s=rate_source()
    s=re.sub(r"\b67\b","71",s)
    s=re.sub(r"\b68\b","72",s)
    def add(key,rule):
        nonlocal s
        assert s.count(key)==1,key
        s=s.replace(key,rule)
    add("V limit,dead,skew;double hard;","V limit,dead,skew;double hard,code[4];")
    add("128*sizeof(double)","132*sizeof(double)")
    add("struct Tape{",extension()+"\nstruct Tape{\n    Envelope env[6];")
    add("a.shape[i]=shape_law(u[i]-z,p.hz[i],p.limit[i],p.dead[i],p.skew[i],p.hard);",
        """a.env[i]=envelope(u[i]-z,v,p.code);
        a.shape[i]=shape_law(u[i]-z,p.hz[i],p.limit[i]*a.env[i].value,p.dead[i],p.skew[i],p.hard);""")
    add("dx[j+30][l]=a.shape[j].drift*(eff[j][l]-v[j+30][l]);",
        """const double de=eff[j][l]-v[j+30][l];
                dx[j+30][l]=a.shape[j].drift*de+
                    a.shape[j].limit*p.limit[j]*(a.env[j].de*de+a.env[j].dv*va);""")
    add("dx[j+30][49+j]+=a.shape[j].limit;","""dx[j+30][49+j]+=a.shape[j].limit*a.env[j].value;
                for(int b=0;b<4;++b)dx[j+30][67+b]+=a.shape[j].limit*p.limit[j]*a.env[j].dg[b];""")
    return s

def compiled(text,mujoco=False):
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    flags=["-O3","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    end=[]
    if mujoco:
        py=Path(mj.__file__).parent
        flags+=["-ffp-contract=off","-I"+str(py/"include"),"-Wl,-rpath,"+str(py)]
        end+=["-x","none",str(py/"libmujoco.so.3.3.0")]
    else:flags+=["-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math","-ffp-contract=fast"]
    key=hashlib.sha256((text+str(flags)+mj.__version__).encode()).hexdigest()[:24]
    path=root/("state"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-",*end,"-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    lib=ct.CDLL(str(path));func=lib.dx_step if mujoco else lib.bundle
    func.argtypes=kernel().argtypes if mujoco else library_fast().argtypes
    func.restype=ct.c_int
    return func

@lru_cache(None)
def dynamic_fn():
    return compiled(dynamic_source())

@lru_cache(None)
def nonlinear_fn():
    s=coupled_source(True)
    assert s.count("shape_law(drift,hz[j],speed[j],dead[j],asym[j],1.0)")==1
    s=s.replace('extern "C" int dx_step',extension()+'\nextern "C" int dx_step')
    s=s.replace("shape_law(drift,hz[j],speed[j],dead[j],asym[j],1.0)",
                "shape_law(drift,hz[j],speed[j]*envelope(drift,va,par+97).value,dead[j],asym[j],1.0)")
    return compiled(s,True)

class DynamicArm(ResponseArm):
    def __init__(self,q,z,mode,gamma):
        super().__init__(q,z,mode,True)
        assert gamma.shape==(4,)
        self.args[0]=np.r_[self.args[0],SD*gamma]
        self.addr[0]=self.args[0].ctypes.data
        self.fn=nonlinear_fn()

def vector(geo,z,m,gamma):
    return np.r_[model_vector(geo,z,m,True),SD*gamma]

def roll_dynamic(p,co,plan,start=0,job=0,snap=None,xyz=None,B=None,sub=2):
    n=len(plan);b=n-start
    assert p.shape==(132,)and co.shape==(n,CELLS)and plan.shape==(n,13)
    assert job in (0,48,72)and 0<=start<=n
    cmds=np.zeros((n,21));cmds[:,:13]=plan
    if snap is None:snap=reset(p)
    x,u=[np.copy(a,order="C")for a in snap]
    assert x.shape==(42,)and u.shape==(6,)
    obs=np.empty((n,12));J=other=score=None
    if xyz is not None:
        assert xyz.shape==(b*50,3)and b>11
        score=np.zeros((3,25))
    if job==48:
        assert xyz is not None and B.shape==(b,8)
        cmds[start:,13:]=B
        J=np.zeros((3,25,48));other=np.zeros((b*5,12,49))
    if job==72:other=np.zeros(n*12*71+2*b*12*72)
    def addr(a):
        if a is None:return None
        assert a.flags.c_contiguous and a.dtype==np.float64
        return a.ctypes.data
    rc=dynamic_fn()(job,addr(p),addr(co),addr(cmds),n,start,sub,5,
        *[addr(a)for a in (x,u,xyz,None,obs,score,J,other,None)])
    if rc:raise ArithmeticError(rc)
    out=dict(obs=obs,snap=(x,u),score=score,J=J)
    if job==48:out["region"]=other
    if job==72:
        H=other[:n*12*71].reshape(n,12,71)
        out["H"]=H*COLS
        if b:
            peak,state=other[n*12*71:].reshape(2,b,12,72)
            out["Y"]=np.concatenate([obs[start:],state[:,:,0],peak[:,:,0]],1)
            out["D"]=np.concatenate([H[start:],state[:,:,1:],peak[:,:,1:]],1)*COLS
    return out

def dynamic_full(d,z,m,gamma):
    o=DynamicArm(d["q"],z,m,gamma)
    hist=o.step(np.repeat(d["u"][:P],50,axis=0),env_for(0,CUT))
    s=o.state()
    e=env_for(0,T*50+1)
    return np.stack([labels(issue(d,o,s,e,None,a,gain)[0])for a,gain in zip(d["changes"],d["gain"])])

def current_profile(d,co,geo,z,m,gamma=None):
    if gamma is None:gamma=np.zeros(4)
    p=vector(geo,z,m,gamma)
    h=len(d["obs"])-1
    a=roll_dynamic(p,co[:h],schedule_open(d["u"][:h]),h,72)
    n=HDIMS[m]
    A=(a["H"][:,:,:n]/TOL[:,None]).reshape(-1,n)
    B=(a["H"][:,:,67:]/TOL[:,None]).reshape(-1,4)
    y=((d["obs"][1:]-a["obs"])/TOL).ravel()
    prior=3.
    # Static nuisance projection and Schur complement. Includes the derivative of its prior.
    V=np.linalg.solve(A.T@A+prior*np.eye(n),np.eye(n))
    cross=V@(A.T@B)
    e0=V@(A.T@y-3.*z[:n])
    rem=B-A@cross
    H=rem.T@rem+3.*cross.T@cross
    rhs=B.T@(y-A@e0)-3.*gamma
    base=np.zeros((67,4));base[:n]=cross
    # Joint regularized LS correction with no learning.
    F=H+3.*np.eye(4)
    correction=np.linalg.solve(F,rhs)
    return dict(profile=base,gram=H,score=rhs,direct=correction,step=np.pad(e0,(0,67-n)),
                mismatch=np.mean(y*y),z=z.copy(),mode=np.asarray(m),gamma=gamma.copy())

def execute_code(info,change,profiled=True,include_step=False):
    z=info["z"].copy();gamma=info["gamma"]+change
    if include_step:z+=info["step"]
    if profiled:z-=info["profile"]@change
    return np.clip(z,-1.,1.),np.clip(gamma,-1.5,1.5)

def dynamic_teacher(d,geo,co,info,act,h=4):
    p=vector(geo,info["z"],int(info["mode"]),info["gamma"])
    tape=np.vstack([schedule_open(d["u"][:P]),next_law(d,d["changes"][act],d["gain"][act])[:h+1]])
    a=roll_dynamic(p,co[:len(tape)],tape,P+1,72)
    slope=a["D"][:,:,67:]
    prof=slope-a["D"][:,:,:67]@info["profile"]
    return a["Y"],slope,prof
