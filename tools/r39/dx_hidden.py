"""DX7+ new actuator programs for the shaping study.
No physical connection. Additional shape laws are used only to generate trajectories.
"""
from dx_task import *

EVAL_SHAPES=("memory","rate","play","reversal","switch")
FAMILIES_TRAIN=("memory","round","compress")
HIDDEN_FILES=ALL+("dx_hidden.py",)
def hidden_source(name):
    code=source()
    beg=code.index("double ds=hz[j]*drift;")
    end=code.index("dz[32+j]=ds;",beg)
    # Distinct latent programs; all preserve command direction at fixed state.
    laws={
        "round":"""
            const double d=dead[j], w=speed[j], r=std::abs(drift);
            const double value=hz[j]*drift*r/(r+d+1.e-10);
            double ds=w*std::tanh(value/w);
            ds*=1.+asym[j]*std::tanh(4.*ds);
        """,
        "compress":"""
            const double d=dead[j], w=speed[j];
            const double cutoff=std::max(0.,std::abs(drift)-d);
            const double value=hz[j]*std::copysign(cutoff,drift);
            const double x=value/w;
            double ds=value/std::sqrt(std::sqrt(1.+x*x*x*x));
            ds*=1.+asym[j]*std::tanh(8.*value);
        """,
        "reversal":"""
            // Held out. Back-drive motion changes the transient speed limit under opposing commands.
            const double d=dead[j], r=std::abs(drift), c=std::max(0.,r-d);
            const double v=hz[j]*std::copysign(c,drift);
            const double dir=std::tanh(5.*v);
            const double lim=speed[j]*(1.+.35*dir*std::tanh(va*6.));
            double ds=std::clamp(v,-lim,lim)*(1.+asym[j]*dir);
        """}
    return code[:beg]+laws[name]+code[end:]

@lru_cache(None)
def hidden_fn(name):
    text=hidden_source(name)
    folder=ROOT/"kernel";folder.mkdir(exist_ok=True,parents=True)
    root=Path(mj.__file__).parent
    key=hashlib.sha256((text+mj.__version__).encode()).hexdigest()[:24]
    path=folder/("hidden"+key+".so")
    with (folder/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".tmp{os.getpid()}")
            sp.run(["g++","-O3","-ffp-contract=off","-std=c++17","-Werror","-Wall","-Wextra","-shared","-fPIC",
                    "-I"+str(root/"include"),"-Wl,-rpath,"+str(root),"-x","c++","-","-x","none",
                    str(root/"libmujoco.so.3.3.0"),"-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).dx_step
    fn.argtypes=kernel().argtypes;fn.restype=ct.c_int
    return fn

def hidden_profile(seed,i,name):
    if name in CLASSES:return program(seed,i,name)
    p,delay=program(seed,i,"memory")
    rng=np.random.default_rng([seed,i,2187])
    p[5]=rng.uniform(.65,1.85,6)
    # Axis-specific programs, including some systems with effectively no dead band.
    d=rng.uniform(.00045,.00160)
    p[6]=d*rng.uniform(.6,1.25,6)
    if rng.random()<.25:p[6]=0.
    a=rng.uniform(-.31,.31)
    p[7]=a+rng.uniform(-.1,.1,6)
    if name=="reversal":
        p[6]=rng.uniform(.0005,.0015,6)
        p[7]=rng.uniform(-.25,.25,6)
    return p,delay

def actual(seed,i,name,sub=2):
    q,d,m=draw(seed,i)
    o=Device(q,d,m,hidden_profile(seed,i,name),sub)
    if name not in CLASSES:o.fn=hidden_fn(name)
    return o

def hidden_init(seed,i,name,probe,sub=2,shared=None):
    if shared is None:shared=common(seed,i,probe)
    o=actual(seed,i,name,sub)
    d,past,e,noiseq=prelude(shared,o,name)
    return d,o,o.state(),past,e,noiseq

def generate_new(seed,i,name,probe,shared):
    d,o,s,past,e,eta=hidden_init(seed,i,name,probe,shared=shared)
    ctrl,fb=law_set(seed,i)
    ys=[];sat=[]
    for a,w in zip(ctrl,fb):
        v,u,flags=issue(d,o,s,e,eta,a,w)
        ys.append(labels(v));sat.append(v[:-1,71].max())
        if len(ys)==1:first=v[:50]
        else:np.testing.assert_array_equal(first,v[:50])
        assert np.max(abs(np.diff(u,axis=0)))<=.02500001
    xs=dict(**{k:v for k,v in d.items()if k not in ("xyz","prepare_goal")},**features(d),changes=ctrl,gain=fb)
    return xs,dict(Y=np.stack(ys),saturated=np.asarray(sat))

def hidden_test(seed,i):
    q,_,_=draw(seed,i)
    t=np.arange(300)
    u=q+.014*np.sin(t[:,None]*.037+np.arange(6))
    rows=[]
    for name in ("round","compress","reversal"):
        o=actual(seed,i,name);state=o.state();e=environment(300,name)
        y=o.step(u,e)
        o.restore(state)
        z=np.vstack((o.step(u[:80],e[:80]),o.step(u[80:],e[80:])))
        np.testing.assert_array_equal(z,y)
        # Per-axis causality: change at 99 ms, only the late command sample can matter.
        alt=u.copy();alt[99:,2]+=.001
        o.restore(state);a=o.step(alt,e)
        start=99+o.delay[2]
        np.testing.assert_array_equal(y[:start+1,:30],a[:start+1,:30])
        # With a fixed incoming set point, a passive shaper cannot step away from it.
        k=np.arange(299)[:,None]-o.delay
        goal=np.where(k<0,q,u[np.maximum(0,k),np.arange(6)])
        v=(goal-y[:-1,75:81])*(y[1:,75:81]-y[:-1,75:81])
        assert v.min()>-1.e-12
        rows.append(float(v.min()))
    return rows
