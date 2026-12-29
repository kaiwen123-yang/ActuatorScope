"""Dynamic controller study. The planner gets schedules of hypotheses, never the realised switch."""
from dx_active import *
JFILES=ACTIVEFILES+("dx_jump.py",)
STABLE=(0,1.)
FAMILY0=(STABLE,(850,.76),(950,.83))
FAMILY1=FAMILY0+((900,1.17),)
# Individual telemetry time 1.000 s; inclusive command register through this time.
OBS_END=1000
SEEN=(OBS_END-CUT)//50  # 6 intervals from t700, last issued command at 1000
DETECTION=tuple((t,g)for t in (800,850,900,950)for g in (.72,.8,.88,1.12,1.22))
def source_jump():
    s=rate_source()
    pairs=[("template<int K> int run(const Motor& p,","template<int K> int run(const Motor& p0,"),
           ("    for(int n=0;n<ticks;++n){","    Motor p=p0;\n    for(int n=0;n<ticks;++n){"),
           ("        const double* input=plan+21*n;","""        const double* input=plan+22*n;
        for(int i=0;i<6;++i)p.kp[i]=p0.kp[i]*input[21];""")]
    for a,b in pairs:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s

@lru_cache(None)
def jump_fn():
    text=source_jump()
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    key=hashlib.sha256((text+str(flags)).encode()).hexdigest()[:22]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    path=root/("jump"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).bundle
    fn.argtypes=library_fast().argtypes;fn.restype=ct.c_int
    return fn

def jump(p,co,h,start,profile,law,target=None,B=None,sub=2):
    """Local forecast. Fixed applied register before intervention. Every world has its own virtual feedback."""
    t,alpha=profile
    n=len(law);len1=n-start
    x,u=[np.copy(a,order="C")for a in h]
    assert p.shape==(128,)and co.shape==(n,CELLS)and law.shape==(n,13)
    assert x.shape==(42,)and u.shape==(6,)and 0<=start<=n and 0.<alpha<=2.
    a=np.zeros((n,22));a[:,:13]=law;a[:,21]=np.where(CUT+50*np.arange(n)>=t,alpha,1.)
    obs=np.empty((n,12));cmd=np.empty((n,6))
    score=J=region=None
    if target is not None:
        assert target.shape==(50*len1,3)and len1>11
        score=np.empty((3,25))
    if B is not None:
        assert target is not None and B.shape==(len1,8)
        a[start:,13:21]=B
        J=np.empty((3,25,48));region=np.zeros((len1*5,12,49))
    def addr(v):
        if v is None:return None
        assert v.flags.c_contiguous and v.dtype==np.float64
        return v.ctypes.data
    rc=jump_fn()(0 if B is None else 48,addr(p),addr(co),addr(a),n,start,sub,5,
                 *[addr(v)for v in (x,u,target,None,obs,score,J,region,cmd)])
    if rc:raise ArithmeticError("jump kernel "+str(rc))
    return dict(obs=obs,U=cmd,snap=(x,u),score=score,J=J,region=region)

def history_state(d,geo,co,z,j,hard):
    p=model_vector(geo,z,j,hard)
    prior=forecast_native(p,co[:P],schedule_open(d["u"][:P]),P)
    return p,prior["snap"]

def response_jump(d,co,spec,profile,action=EMPTY,B=None,observed=None,sub=2):
    p,h=spec
    law=next_law(d,action)
    if observed is not None:
        assert observed.shape==(SEEN+1,6)
        law[:len(observed)]=schedule_open(observed)
    return jump(p,co[P:],h,1,profile,law,d["xyz"],B,sub)

def world_jump(d,co,spec,profile,sub=2):
    out=response_jump(d,co,spec,profile,B=basis("hinge"),sub=sub)
    A,b,g=problem(out["score"],out["J"],out["region"],guard=1.)
    return dict(score=out["score"],A=A,b=b,t=g,profile=profile,spec=spec)

def decide_joint(d,co,worlds,steps=STRIDE,sub=2):
    direction,m=joint_direction(worlds,basis("hinge"))
    count=0
    if np.any(direction):
        for scale in steps:
            u=direction*scale
            for w in worlds:
                cost=response_jump(d,co,w["spec"],w["profile"],u,sub=sub)["score"]
                count+=1
                if not admissible(cost-w["score"]):break
            else:return u,m,count
    return EMPTY.copy(),m,count

def prefix_measure(context,action,amps_noise):
    # Gather 750..1000 ms after actual application of each plan, not the baseline's future telemetry.
    d,sim,state,past,e,eta=context
    sim.restore(state)
    u=d["u"][-1];sent=[u];measured=[]
    for i in range(SEEN):
        sim.step(u,e[50*i:50*(i+1)])
        q=sim.x[12:18]+eta[i];amps=sim.x[24:30]+amps_noise[i]
        measured.append(np.r_[q,amps])
        raw=d["base"][i]+.18*(d["goal"][i]-q)+action[i]
        u,_=clip_command(raw,u,d["q"])
        sent.append(u)
    return np.stack(sent),np.stack(measured)

def detect(co,spec,issued,observations):
    # Fresh innovation likelihood, discount base mismatch at first two packets before any hypothesized event.
    u=schedule_open(issued[:-1])
    p,h=spec
    assert len(u)==SEEN and observations.shape==(SEEN,12)
    trials=(STABLE,)+DETECTION
    y=np.stack([jump(p,co[P:P+SEEN],h,SEEN,v,u)["obs"]for v in trials])
    residual=(observations-y)/TOL
    # Common radial scale for each channel, never inferred from true timing or post-decision measurements.
    size=np.sqrt(1.+np.mean(residual[0,:2]**2,0))
    cost=np.mean((residual[:,2:]/size)**2,(1,2))
    j=int(np.argmin(cost))
    evidence=(cost[0]-cost[j])/(.5+cost[j])
    return trials[j],float(evidence),cost

def recovery_basis():
    k=np.array([6,7,8,9,12,15,18,21,25])
    v=np.zeros((L,8))
    for j in range(8):v[SEEN:,j]=np.interp(np.arange(SEEN,L),k,np.eye(9)[j])
    assert np.all(v[:SEEN]==0.)and np.all(v[-8:]==0.)
    return v

def repair(d,co,spec,profile,command,issued):
    # The first 200 ms have already happened. Do not claim any recovery of an early failure.
    goal=response_jump(d,co,spec,profile)["score"]
    B=recovery_basis()
    center=command.copy()
    solution=response_jump(d,co,spec,profile,center,B,issued)
    y=solution["score"]
    D=solution["J"][1:].reshape(50,48)
    norms=np.linalg.norm(D,axis=1)
    valid=norms>1.e-6
    slack=(goal[1:]-y[1:]).ravel()
    A=D[valid]/norms[valid,None]
    best=command.copy()
    def penalty(score):
        change=score[1:]-goal[1:]
        effort=change[:,1:]/np.tile(np.repeat([.002,.0015],6),2)
        ok=bool(admissible(change))
        leak=float(np.maximum(effort-.00005,0.).sum()+np.maximum(change[:,0],0.).sum())
        return (not ok,leak,float(change[-1,0]))
    merit=penalty(y)
    # Try dropping the suffix or paying back violations over both remaining cumulative windows.
    reset0=command.copy();reset0[SEEN:]=0.
    choices=[reset0]
    for size in (.00035,.00012):
        b=slack[valid]/(size*norms[valid])
        # Permit negative slack when no feasible direction exists. Acceptance replays full forecast.
        x=lin(np.r_[np.zeros(48),-1.],np.column_stack([A,np.ones(len(b))]),b,
              [(-1.,1.)]*48+[(None,1.5)])
        if x is not None:
            direction=B@x[:-1].reshape(8,6)
            for f in (1.,.33):choices.append(center+size*f*direction)
    for trial in choices:
        assert np.array_equal(trial[:SEEN],command[:SEEN])
        score=response_jump(d,co,spec,profile,trial,observed=issued)["score"]
        candidate=penalty(score)
        if candidate<merit:merit=candidate;best=trial
    return best
