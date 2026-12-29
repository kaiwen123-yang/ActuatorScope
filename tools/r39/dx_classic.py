"""History-only nonlinear system identification baselines, with explicit compute budgets.

The most expressive bank knows the plausible equation family, but does not receive
a per-trajectory label or the held-out speed, dead-band and switch mechanisms.
"""
import time
from dx_task import *

SIZE=(13,31,37,49)
BASIC=("m0","gn3","wide")
DAMP=np.array([.052,.085,.074,.020,.020,.009])
R=np.repeat([.00025,.025],6)
def decode(z,mode):
    # theta order: mass, delta_kp, delta_shaft_d, kd, rate, delay, hz, drag, length.
    assert len(z)==49 and mode in range(4)
    p=np.zeros((8,6))
    m=.39+.21*z[0]
    delta=np.array([.18*z[1:7],.30*z[7:13]])
    p[0:2]=1.
    delay=BASE.copy()
    if mode>=1:
        p[0]=1.+.13*z[13:19]
        p[1]=1.+.24*z[19:25]
        delay=delay+np.rint(2.+2.*z[25:31]).astype(np.int64)
    if mode>=2:p[2]=115.+53.*z[31:37]
    if mode>=3:
        p[3]=DAMP*(1.+.45*z[37:43])
        p[4]=.003+.0014*z[43:49]
    return m,delta,p,delay

def new_device(q,z,mode):
    m,d,p,r=decode(z,mode)
    return Device(q,d,m,(p,r))

def inputs(d):
    return d["q"],np.repeat(d["u"][:-1],50,axis=0),d["obs"][1:]

def replay_id(q,tape,z,mode,stay=False):
    o=new_device(q,z,mode)
    trace=o.step(tape,env_for(0,len(tape)))
    u=np.vstack([trace[50::50,OBS],o.x[OBS]])
    if stay:return o,u
    return u

def nominal(d):
    z=np.zeros(49)
    z[0]=np.clip((d["m0"]-.39)/.21,-1.,1.)
    return z

def project(d,mode=0,steps=3,z0=None):
    q,u,y=inputs(d)
    z=np.zeros(49)if z0 is None else z0.copy()
    n=SIZE[mode]
    scale=1.e-4
    nc=0
    best=None
    for t in range(steps+1):
        y0=replay_id(q,u,z,mode);nc+=1
        r=((y-y0)/R).ravel()
        cost=float(r@r+3*z@z)
        if best is None or cost<best[0]:best=cost,z.copy(),float(np.mean(r*r))
        if t==steps:break
        J=np.empty((y.size,n))
        for j in range(n):
            b=z.copy()
            if 25<=j<31:
                # Derivative toward an adjacent integer delay. No fractional-delay simulator.
                h=-.5 if z[j]>=1. else .5
            else:h=scale
            b[j]+=h
            J[:,j]=((replay_id(q,u,b,mode)-y0)/(R*h)).ravel()
        nc+=n
        step=np.linalg.solve(J.T@J+3*np.eye(n),J.T@r-3*z[:n])
        z[:n]=np.clip(z[:n]+step,-1.,1.)
        if mode:z[25:31]=.5*np.rint(2*z[25:31])
    return (*best,nc)

def identify(d):
    guesses=np.zeros((3,49)); guesses[0]=nominal(d)
    fits=[project(d,m,(3 if m==0 else 4))for m in range(4)]
    # Select by normalized replay plus prior and a fixed per-parameter penalty.
    scores=np.array([a+.5*s for (a,_,_,_),s in zip(fits,SIZE)])
    j=int(np.argmin(scores))
    guesses[1]=fits[0][1];guesses[2]=fits[j][1]
    return dict(theta=guesses,modes=np.array([0,0,j]),all_theta=np.stack([f[1]for f in fits]),
                error=np.array([f[2]for f in fits]),scores=scores,calls=np.array([f[3]for f in fits]))

def predict(d,z,mode):
    q,u,y=inputs(d)
    sim,_=replay_id(q,u,z,mode,stay=True)
    state=sim.state()
    e=env_for(0,T*50+1)
    yh=[];uh=[]
    for a,w in zip(d["changes"],d["gain"]):
        v,cmd,_=issue(d,sim,state,e,None,a,w)
        yh.append(labels(v));uh.append(cmd)
    return np.stack(yh),np.stack(uh)

def subset(d):
    return {k:d[k]for k in ("q","obs","u","m0","base","goal","changes","gain")}

def evaluate(x):
    start=time.monotonic()
    sols=identify(x)
    elapsed=time.monotonic()-start
    preds=[predict(x,z,int(mode))for z,mode in zip(sols["theta"],sols["modes"])]
    return dict(**sols,sec=np.asarray([elapsed,time.monotonic()-start]),
                Y=np.stack([t[0]for t in preds]),U=np.stack([t[1]for t in preds]))
