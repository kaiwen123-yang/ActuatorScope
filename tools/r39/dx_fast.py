"""Fast local model for B and C. Geometry uses only the known arm and task path.
The full nonlinear Device is still the execution and test reference.
"""
from dx_classic import *
FASTFILES=ALL+("dx_classic.py","dx_fast.py","dx_fast.cpp")
CELLS=6+2*28*48
CODEFILE=SRC/"dx_fast.cpp"
STEP_COLS=np.r_[np.array([.21]),.18*plant.KP,.3*plant.D,.13*plant.KD,.24*plant.RATE,
                np.full(6,2.),np.full(6,53.),.45*DAMP,np.full(6,.0014)]
DBL=ct.c_void_p
@lru_cache(None)
def library_fast():
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    key=hashlib.sha256(CODEFILE.read_bytes()+str(flags).encode()).hexdigest()[:20]
    path=root/("response"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,str(CODEFILE),"-o",str(tmp)],check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).response
    fn.argtypes=[ct.c_int,DBL,DBL,DBL]+[ct.c_int]*4+[DBL]*9
    fn.restype=ct.c_int
    return fn

def fields(model,data,q):
    M,g,_,_,tip=plant.terms(model,data,q,np.zeros(6))
    center=tip-.035*data.body("link6").xmat.reshape(3,3)[:,0]
    return np.concatenate((M.ravel(),g,tip,center))

def expansion(model,data,q):
    h=.0004
    func=lambda x:fields(model,data,x)
    base=func(q)
    unit=np.eye(6)*h
    lo,hi=[np.stack([func(q+sgn*v)for v in unit])for sgn in (-1,1)]
    grad=(hi-lo)/(.0008)
    mixed=[]
    for a,v in enumerate(unit):
        for b in range(a,6):
            if a==b:y=hi[a]-2*base+lo[a]
            else:
                u=unit[b]
                y=(func(q+v+u)+func(q-v-u)-func(q+v-u)-func(q-v+u))*.25
            mixed.append(y/(h*h))
    return np.vstack([base,grad,mixed])

def anchor(q):
    # Sphere inertia is exactly linear in mass at a fixed position and radius.
    a=expansion(plant.robot(0.),mj.MjData(plant.robot(0.)),q)
    b=expansion(plant.robot(1.),mj.MjData(plant.robot(1.)),q)
    return np.r_[q,a.ravel(),(b-a).ravel()]

def prepare(q,ref,knots=3):
    # The commanded trajectory has one known amplitude and progress in [0,1].
    # No measured response used. Reusable across all candidate drivers and branches.
    diff=ref-q
    v=diff[np.argmax(np.linalg.norm(diff,axis=-1))]
    knot=np.linspace(0.,1.,knots)
    a=np.stack([anchor(q+l*v)for l in knot])
    index=np.argmin(abs((diff@v/(v@v+1.e-14))[:,None]-knot),1)
    return a[index].copy()

def compile_geo(d,knots=3):
    # Only supplied start and future task positions, remaining earlier packets need no reference.
    q=d["q"]
    ref=np.vstack((np.tile(q,(P+1,1)),d["goal"]))
    return prepare(q,ref,knots)

def params(q,z,mode,geo=None,continuous=True):
    if geo is None:geo=Geometry(q)
    m,d,p,delay=decode(z,int(mode))
    if continuous and mode:delay=BASE+2.+2.*z[25:31]
    return np.concatenate([plant.JROT,plant.K,plant.D*(1.+d[1]),plant.BA,plant.KT,plant.KP*(1.+d[0]),
                    plant.KD*p[0],plant.RATE*p[1],plant.BETA,plant.CAP,p[2],p[3],p[4],delay,
                    geo.model.dof_damping,q,q+geo.g0/plant.K,geo.g0,[m]]).astype("d")

def reset(par):
    q=par[90:96]
    return np.concatenate([par[96:102],np.zeros(6),q,np.zeros(6),par[102:108]/plant.KT,q,np.zeros(6)]),q

def schedule_open(tape):
    return np.pad(tape,((0,0),(0,7)))

def next_law(d,change=ZERO8,fb=.18):
    plan=np.zeros((T,13))
    plan[0,:6]=d["u"][-1]
    plan[1:,:6]=d["base"]
    plan[1:1+len(change),:6]+=change
    plan[1:,6:12]=d["goal"]
    plan[1:,12]=fb
    return plan

def simulate(par,co,plan,start,snapshot=None,target=None,sens=0,sub=2,refresh=2,trace=False):
    fn=library_fast()
    n=len(plan)
    if snapshot is None:snapshot=reset(par)
    x,last=[np.copy(v,order="C")for v in snapshot]
    assert x.shape==(42,)and last.shape==(6,)
    assert par.shape==(109,)and co.shape==(n,CELLS)and plan.shape==(n,13)
    if target is not None:assert target.shape==((n-start)*50,3)
    assert (sens in (0,48,56))and 0<=start<=n
    if sens==48:assert (n-start)>11 and target is not None
    tr=np.empty((50*n,80))if trace else None
    obs=np.empty((n,12));cmd=np.empty((n,6))
    score=np.zeros((3,25))if target is not None else None
    ids=np.empty((n,12,49))if sens==56 else None
    jac=np.zeros((3,25,48))if sens==48 else None
    def addr(a):
        if a is None:return None
        assert a.dtype==np.float64 and a.flags.c_contiguous
        return a.ctypes.data
    rc=fn(sens,addr(par),addr(co),addr(plan),n,start,sub,refresh,
          *[addr(a) for a in (x,last,target,tr,obs,score,jac,ids,cmd)])
    if rc:raise ArithmeticError("fast local model rejected code "+str(rc))
    return dict(x=x,prev=last,snap=(x,last),trace=tr,obs=obs,U=cmd,score=score,J=jac,H=ids)

def replay_fast(d,z,mode,co,full=True,refresh=2):
    p=params(d["q"],z,mode)
    out=simulate(p,co[:P],schedule_open(d["u"][:P]),P,sens=56 if full else 0,refresh=refresh)
    if full:out["H"]*=STEP_COLS
    return p,out

def aligned(seed,i,family):
    q,d,m=draw(seed,i)
    p,delay=program(seed,i,family)
    assert family in MODES
    z=np.zeros(49)
    k=MODES.index(family)
    z[0]=(m-.39)/.21;z[1:7]=d[0]/.18;z[7:13]=d[1]/.3
    if k:
        z[13:19]=(p[0]-1.)/.13;z[19:25]=(p[1]-1.)/.24;z[25:31]=(delay-BASE-2.)/2.
    if k>=2:z[31:37]=(p[2]-115.)/53.
    if k==3:z[37:43]=(p[3]/DAMP-1.)/.45;z[43:49]=(p[4]-.003)/.0014
    assert abs(z).max()<=1.+1.e-9
    return z,k
