"""P19 history-only regeneration, weighted motor-balance observation and time-base checks."""
from base39 import *
import ctypes as ct
from functools import lru_cache
import subprocess as sp
import tempfile
import fcntl
sys.path.insert(0,str(CODE/"tools"))
import p19_bench as bench
import p19_reference as rk
import p19_inputs as measurement
from jobs39 import job,run

ROOT=OUT/"balance"
for q in ("kernel","history","report","pred","pilot","model"):
    (ROOT/q).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
TICKS=(119,159,199,239)
LAGS=(6,12,24,48,96)
CASES=tuple((s,k)for s,n in [("train",1024),("dev",256)]for k in range(0,n,32))
K=.5994
J=.0008766
B=.012
STEP=64
MANIFEST=CODE/"results/p19_manifest.csv"


def source():
    return {**signed(__file__,bench.__file__,rk.__file__,rk.SOURCE,measurement.__file__,MANIFEST,
            CODE/"tools/p11_step.cpp",CODE/"tools/p19_axis.cpp"),"substeps":STEP}


@lru_cache(None)
def engine():
    # Capture the state before each RK4 substep. Do not alter any of the equations or issue future plans.
    script=Path(rk.SOURCE).read_text()
    a="namespace ref19 {"
    b="for(int sub=0;sub<steps;sub++) {"
    assert script.count(a)==script.count(b)==1
    script=script.replace(a,a+"""
    static thread_local double* tap=nullptr;
    extern "C" void observe19(double* y){tap=y;}
    """).replace(b,b+"""
        if(tap){
            double* z=tap+5*(index*steps+sub);
            z[0]=x[0]; z[1]=x[1]; z[2]=x[4];
            z[3]=shaft(x,p,m); z[4]=force(x,p,m);
        }
    """)
    lib=ROOT/"kernel"/("history_"+hashlib.sha256(script.encode()).hexdigest()[:21]+".so")
    with (ROOT/"kernel/build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not lib.exists():
            out=lib.with_suffix(".part")
            sp.run(["g++",*bench.FLAGS,"-x","c++","-","-o",str(out)],input=script,text=True,check=True)
            out.replace(lib)
    obj=ct.CDLL(str(lib))
    obj.axis19=obj.digital19
    obj.axis19.argtypes=[ct.c_int]*4+[ct.c_void_p]*9
    obj.axis19.restype=None
    obj.observe19.argtypes=[ct.c_void_p]
    obj.observe19.restype=None
    return obj


def generate(part,start):
    assert (part,start)in CASES
    d=bench.batch(part,start)
    u=d["u"]
    run=engine()
    raw=np.empty((len(u),240*STEP,5))
    args=bench.initial(u),d["params"],d["mech"],d["external"][:,:240],u[:,None],np.zeros((len(u),1)),STEP
    run.observe19(raw.ctypes.data)
    try:
        y,final,signal=bench.rollout(run,*args)
    finally:
        run.observe19(None)
    # Compare with an independently compiled unmodified file.
    y0,x0,s0=bench.rollout(rk.build(ROOT,True),*args)
    for a,b in [(y,y0),(final,x0),(signal,s0)]:
        np.testing.assert_array_equal(a,b)
    y=y[:,0]
    assert np.isfinite(raw).all()
    np.testing.assert_array_equal(y[...,0],raw[:,::STEP,0])
    np.testing.assert_array_equal(y[...,2],raw[:,::STEP,2])
    np.testing.assert_array_equal(y[...,3],raw[:,::STEP,3])
    pub={k:d[k]for k in ("u","plan","gain","ref","key")}
    pub.update(bench.sensors(d,dict(h=y)))
    pub["feedback_step"]=np.array([[.0001]])
    expected=next(a["inputs"]for a in table(MANIFEST)if a["split"]==part and int(a["first"])==start)
    with tempfile.TemporaryDirectory(dir=ROOT/"kernel")as temp:
        f=Path(temp)/"inputs.mat"
        bench.save(f,pub)
        actual=sha(f)
    print(part,start,actual,expected==actual,flush=True)
    return pub,raw,y,dict(actual=actual,expected=expected,identical=actual==expected)


def phi(x):
    return 30.*(x*(1.-x))**2


def linear(a,current,clock):
    # a and current have trailing dimension equal to the number of distinct received readings.
    L=.001*(clock[-1]-clock[0])
    x=.001*(clock-clock[0])/L
    assert L>0. and (np.diff(x)>0.).all()
    first=x**3*(10.+x*(-15.+6.*x))
    moment=x**4*(7.5+x*(-12.+5.*x))
    width=np.diff(first)
    t=(np.diff(moment)-x[:-1]*width)/np.diff(x)
    integral=current[...,:-1]@width+np.diff(current,axis=-1)@t
    slopes=np.diff(a,axis=-1)/(L*np.diff(x))
    speed=slopes@width
    accel=(np.diff(slopes,axis=-1)@phi(x[1:-1]))/L
    return np.stack([K*integral,K*integral-J*accel-B*speed,
                     J*accel,B*speed,K*current[...,-1],a[...,-1],speed],-1)


def dense(history,left,right):
    n=(right-left)*STEP
    assert n>=2 and n%2==0
    v=history[:,left*STEP:right*STEP+1]
    x=np.arange(n+1,dtype="d")/n
    weights=np.ones(n+1)
    weights[1:-1:2]=4.
    weights[2:-1:2]=2.
    weights/=3.*n
    mass=phi(x)*weights
    # Dense reference only. Remove a constant angle to reduce cancellation in the quadrature.
    a=v[...,0]-v[:,:1,0]
    L=.001*(right-left)
    w1=60.*x*(1.-x)*(1.-2.*x)*weights
    w2=60.*(1.-6.*x+6.*x*x)*weights
    projection=np.einsum("htk,t->hk",v[...,2:],mass)
    curr,shaft,friction=projection.T
    target=shaft+friction
    check=K*curr-J*(a@w2)/L**2+B*(a@w1)/L
    return np.stack([target,shaft,friction,K*curr,check-target],-1)


def endpoints(visible,tick,msec):
    # Which rows are available is decided on receipt time alone.
    indices=np.flatnonzero(visible[:tick+1])
    stop=indices[-1]
    first=np.searchsorted(indices,stop-msec,side="right")-1
    assert first>=0
    return indices[first:]


def representation(view,tick,fresh,age,counts):
    # No source ages for clocks that only supply a placeholder.
    output=[]
    for msec in LAGS:
        use=endpoints(fresh,tick,msec)
        t=use.astype("d")-age[use].astype("d")
        i=bench.VIEWS.index(view)
        x=linear(counts[:,use,0]*bench.RES[i],counts[:,use,1]*.01,t)
        lag=np.broadcast_to([t[-1]-t[0],tick-t[-1],len(use)],(len(x),3))
        output.append(np.column_stack((x,lag)))
    return np.stack(output,1)


def extract(pub,raw,y):
    n=len(y)
    ix=bench.VIEWS.index("clock")
    keys=pub["key"]
    x=np.empty((n,5,4,5,10))
    labels=np.empty((n,5,4,5,7))
    for begin in range(0,n,8):
        rows=slice(begin,begin+8)
        flags=pub["fresh"][begin]
        age=pub["age"][begin]
        assert (flags[None]==pub["fresh"][rows]).all()
        assert (age[None]==pub["age"][rows]).all()
        # The measurement source for hidden-age views is used ONLY to score the target interval.
        known=np.where(flags[ix],np.arange(240)-age[ix].astype(int),-1)
        true_time=np.maximum.accumulate(known)
        cache={}
        for j,name in enumerate(bench.VIEWS):
            if name!="clock":
                assert (age[j]==2).all()
            values=pub["counts"][rows,j]
            for k,tick in enumerate(TICKS):
                x[rows,j,k]=representation(name,tick,flags[j],age[j],values)
                for q,H in enumerate(LAGS):
                    indices=endpoints(flags[j],tick,H)
                    f,g=true_time[indices[0]],true_time[indices[-1]]
                    assert 0<=f<g<tick
                    if (f,g)not in cache:
                        cache[f,g]=dense(raw[rows],f,g)
                    labels[rows,j,k,q,:5]=cache[f,g]
                    labels[rows,j,k,q,5:]=[g-f,tick-g]
                if k==0:
                    alt=values.copy()
                    alt[:,tick+1:]*=-1
                    np.testing.assert_array_equal(x[rows,j,k],representation(name,tick,flags[j],age[j],alt))
        # Check even the slow view against the original schedule without using that schedule as input.
        seed,parent=map(int,keys[begin,:2])
        rng=np.random.default_rng([seed,parent,93])
        ts=np.arange(240)
        source=np.maximum.accumulate(np.maximum(0,ts-rng.integers(1,4,240)))
        for j in range(5):
            use=flags[j].astype(bool)&(ts>10)
            np.testing.assert_array_equal(true_time[use],source[use])
    np.testing.assert_array_equal(labels[:,0],labels[:,1])
    np.testing.assert_array_equal(pub["counts"][:,0],pub["counts"][:,1])
    histories=[]
    for name in bench.VIEWS:
        views=measurement.visible(pub,name)["rx"]
        histories.append(np.stack([views[:,k-99:k+1]for k in TICKS],1).astype("f"))
    history=np.stack(histories,1)
    np.testing.assert_array_equal(history[:,0,:,:,:3],history[:,1,:,:,:3])
    # Only these arrays are released to estimators. Hardware labels remain in the other file.
    seen=dict(projections=x,history=history)
    teacher=dict(reference=labels,now=y[:,TICKS][:,:,:4],terminal_velocity=raw[:,np.array(TICKS)*STEP,1])
    return seen,teacher


def files(part,start):
    return [ROOT/"history"/(f"{part}_{start:04d}"+s)for s in (".visible.npz",".label.npz",".json")]


def execute(part,start):
    pub,a,b,info=generate(part,start)
    x,y=extract(pub,a,b)
    visible,g,r=files(part,start)
    save(visible,**x)
    save(g,**y)
    discrepancy=y["reference"][...,4]
    write(r,dict(part=part,start=start,source=source(),observations=sha(visible),supervision=sha(g),manifest=info,
          gaps=dict(maximum=float(abs(discrepancy).max()),rms=float(np.mean(discrepancy**2)**.5))))
    print(read(r)["gaps"],flush=True)


def get(part,first,labels=False):
    a,b,m=files(part,first)
    k=read(m)
    assert k["source"]==source()
    p=b if labels else a
    assert sha(p)==k["supervision"if labels else "observations"]
    return load(p)


if __name__=="__main__":
    execute(sys.argv[1],int(sys.argv[2]))
