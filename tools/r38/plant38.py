"""Double-precision RK4 teacher with optional signed external step, never imported by the observer."""
import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import subprocess
import sys
import numpy as np
from core38 import D, SPEC, P1, LOOP, ROOT, DOC, TRAIN, FIT, PILOT, raw, read, load, save, write, sha, signed
import plant37 as ref
import draw37 as draw
from base37 import SIGMA

# The channel changes a physical RHS only after the hidden event. No feedback to the predictor.
def replace_once(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


CPP = replace_once(ref.CORE, "change,drag;", "change,drag,external;")
CPP = replace_once(CPP, "-drag*x.w*slip)/inertia", "-drag*x.w*slip-external)/inertia")
CPP = replace_once(CPP, "a.tx=p[22];", "a.tx=p[22];a.external=p[23];")
CPP = replace_once(CPP, "param+i*23", "param+i*24")
CPP = replace_once(CPP, "void integrate37(", "void integrate38(")


@lru_cache(None)
def kernel():
    name = D/"tmp"/("reference_"+hashlib.sha256(CPP.encode()).hexdigest()[:20]+".so")
    with (D/"tmp/compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not name.exists():
            dest = name.with_suffix(".part")
            subprocess.run(["g++","-std=c++17","-O3","-fopenmp","-ffp-contract=off",
                            "-fPIC","-shared","-x","c++","-","-o",str(dest)],
                           input=CPP,text=True,check=True)
            dest.replace(name)
    fn = ct.CDLL(str(name)).integrate38
    fn.argtypes = [ct.c_int]*5+[ct.c_void_p]*7
    fn.restype = None
    return fn


def simulate(z, u, x=None, prev=None, start=0, sub=4, dense=False):
    n,h = u.shape
    if x is None:
        x,prev = np.zeros((n,10)),np.zeros(n)
    assert z.shape == (n,24) and x.shape == (n,10) and prev.shape == (n,)
    assert sub in (2,4,8,16) and n and h
    v = [np.ascontiguousarray(a,dtype="d") for a in [z,x,prev,u]]
    out = [np.empty((n,10)), np.empty((n,h,10)), np.empty((n,h,6) if dense else 0)]
    kernel()(n,h,start,sub,int(dense),*[a.ctypes.data for a in v+out])
    assert all(np.isfinite(a).all() for a in out)
    return out


def fork(z, u, state, plans, sub=4, dense=False):
    n,k,h = plans.shape
    tile = lambda a: np.repeat(a, k, axis=0)
    _,y,v = simulate(tile(z), plans.reshape(n*k,h), tile(state), tile(u[:,-1]), u.shape[1], sub, dense)
    return y.reshape(n,k,h,10), v.reshape(n,k,h,6) if dense else None


LABELS = ("stationary","preload","load","dry","gear","clock","mix","idle_load","idle_mix","external",
          "external_mix","future")


def design(tag):
    seed,n,L,case = SPEC[tag]
    rng = np.random.default_rng([seed,38091])
    choices = ("stationary","preload","load","dry","gear","clock","mix","idle_load","idle_mix")
    if case == "train":
        choices = (*choices,"external","external_mix","preload","mix","idle_load","stationary","external")
    if case not in ("train","ordinary","heavy"):
        choices = (dict(rest="preload",move="preload",long="preload",inertia="idle_load",
                        restart="idle_mix").get(case,case),)
    group = np.array(choices)[rng.permutation(n) % len(choices)]
    hard = (rng.random(n)<.35) | (case=="heavy")
    z,u = draw.devices(seed,n,L,hard,np.zeros(n,bool))
    z = np.column_stack((draw.duplicate(z),np.zeros(2*n)))
    u = draw.duplicate(u)
    gap = rng.integers(6, min(L-68,146),n)
    restart = rng.choice([0,1,2,3,5,8,12],n)
    if case in ("rest","move","long","inertia","restart"):
        gap[:] = dict(rest=92,move=92,long=150,inertia=60,restart=60)[case]
        restart[:] = 0 if case=="rest" else 5
    idle = np.isin(group, ("preload","idle_load","idle_mix"))
    side = rng.choice([-1.,1.],n)
    pulse = side*rng.uniform(.052,.11,n)
    relaunch = side*rng.uniform(.022,.095,n)
    stop = L-restart-gap
    assert (stop>=55).all()
    for i in range(n):
        sl = slice(2*i,2*i+2)
        if idle[i]:
            u[sl,stop[i]-7:stop[i]] = pulse[i]
            if group[i]=="preload":
                u[2*i+1,stop[i]-7:stop[i]] *= -1
            u[sl,stop[i]:L-restart[i]] = 0.
            if restart[i]:
                u[sl,L-restart[i]:] = relaunch[i]*np.minimum(1.,np.arange(1,restart[i]+1)/5)
        else:
            u[sl,-5:] = relaunch[i]*np.linspace(.15,1.,5)
    seen = np.where(rng.random(n)<.6, rng.integers(1,11,n), rng.integers(11,65,n))
    at = np.where(idle, stop+(rng.random(n)*gap).astype(int), L-seen)
    at[group=="future"] = L+rng.integers(0,9,(group=="future").sum())
    adapted = np.where(group=="external_mix","mix",group)
    draw.intervene(z,adapted,at,rng)
    external = np.isin(group,["external","external_mix"])
    z[1::2,16][external] = at[external]
    z[1::2,23][external] = rng.choice([-1.,1.],external.sum())*rng.uniform(.04,.15,external.sum())
    # A few training and calibration pairs have opposite pulse and matched current movement.
    assert (z[:,16] >= 48).all()
    assert (z[::2,23] == 0).all()
    plans = draw.library(seed,n)
    ticks = np.arange(50)[None,:]
    peak = rng.uniform(.024,.080,(n,1))*rng.choice([-1.,1.],(n,1))
    ramp = lambda t: np.clip(t,0.,1.)
    goal = ramp((ticks+1)/5.)-1.75*ramp((ticks-8)/7.)+1.3*ramp((ticks-24)/6.)
    sine = np.sin(rng.uniform(.12,.33,(n,1))*(ticks+1)+.003*ticks*ticks)*ramp((ticks+1)/5.)
    target = draw.duplicate(np.where(np.arange(n)[:,None]%2,goal,sine)*peak*ramp((43-ticks)/6.)).astype("f")
    noise = draw.duplicate(rng.normal(size=(n,L+50,3))*SIGMA)
    return z,u,plans,target,noise,group,gap,restart


def create(tag):
    z,u,plans,target,noise,group,gap,restart = design(tag)
    n,L = len(u)//2,u.shape[1]
    x,tape,_ = simulate(z,u)
    packet = ref.receive(tape,noise[:,:L])
    for a in (packet[:,:48],u[:,:48],target,plans):
        np.testing.assert_array_equal(a[::2],a[1::2])
    before = (np.arange(L)[None,:] < z[1::2,16:17]) & (group!="preload")[:,None]
    np.testing.assert_array_equal(packet[::2][before],packet[1::2][before])
    # The public file is the entire legal prediction interface. Never store noise or pair IDs in it.
    save(raw(tag),cmd=u,packet=packet,plans=plans,ref=target)
    h = dict(z=z,x=x,past=tape[..., :6].astype("f"),noise=noise[:,L:],
             label=np.array([LABELS.index(g) for g in group]),gap=gap,restart=restart)
    if tag not in LOOP:
        y,_ = fork(z,u,x,plans)
        np.testing.assert_array_equal(y[:,1,:2],y[:,3,:2])
        h.update(truth=y[..., :6].astype("f"), mean_shaft=y[...,9].astype("f"))
    save(raw(tag,"teacher"),**h)
    write(raw(tag,"index"),dict(spec=SPEC[tag],visible=sha(raw(tag)),teacher=sha(raw(tag,"teacher")),
          source=signed(__file__,ref.__file__,draw.__file__,ROOT/"tools/r36/p1m.py"),
          parents=n, counts={g:int((group==g).sum())for g in LABELS}))
    print("generated",tag,n,L,flush=True)


def validate():
    report = {}
    for tag in PILOT:
        z,u,plans,_,noise,group,*_ = design(tag)
        x,tape,d = simulate(z,u,dense=True)
        x0,t0,d0 = ref.propagate(z[:,:23],u,dense=True)
        same = z[:,23]==0
        for a,b in [(x,x0),(tape,t0),(d,d0)]:
            np.testing.assert_array_equal(a[same],b[same])
        mid,left,_ = simulate(z,u[:,:137])
        stop,right,_ = simulate(z,u[:,137:],mid,u[:,136],137)
        np.testing.assert_array_equal(tape,np.concatenate([left,right],1))
        np.testing.assert_array_equal(stop,x)
        fine,t2,_ = simulate(z,u,sub=8)
        y,env = fork(z,u,x,plans,dense=True)
        high,_ = fork(z,u,fine,plans,sub=8)
        assert (env[...,0]>=abs(y[...,5])).all() and (env[...,2]>=abs(y[...,4])).all()
        if tag=="pilot_shift":
            np.testing.assert_array_equal(tape[::2],tape[1::2])
            assert (y[::2]!=y[1::2]).any()
        report[tag] = dict(exact_native_rows=int(same.sum()),resumed=len(u),
            half_step_rmse=np.sqrt(np.mean((y-high)**2,axis=(0,1,2))).tolist(),
            max_grid_amp=float(env[...,0].max()),max_grid_shaft=float(env[...,2].max()))
    # At rest immediately after an external step, J*dw/dt = -external.
    z = np.repeat(z[:1],2,0)
    z[:,16] = 0
    z[:,23] = [-.1,.1]
    _,y,_ = simulate(z,np.zeros((2,1)),sub=8)
    assert y[0,0,3]>0 and y[1,0,3]<0
    report["sign_q_rad"] = y[:,0,3].tolist()
    write(D/"results/reference.json",report)
    print(report)


if __name__ == "__main__":
    if sys.argv[1]=="check":
        validate()
    else:
        for k in sys.argv[1:]:
            create(k)
