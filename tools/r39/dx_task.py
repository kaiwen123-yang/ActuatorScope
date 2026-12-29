"""DX arm development problem. Sensor and task packets are separate from private state.

An action is assigned at 700 ms. The first modifiable reference is sent at 750 ms.
The low-level feedback is evaluated from each branch's own sensor at issue time.
"""
from dx_plant import *
from mx_tasks import Z,rms,ramp
from mx_policy import Brake
from mx_linear import assemble,state_matrices,filter_history,tau_read

P=14
N=48
T=N-P
D=8
L=T-1
WINS=(4,11,L)
CUT=50*P
LIVE=CUT+50
OBS=np.r_[12:18,24:30]
ALL=FILES+("mx_linear.py","mx_tasks.py","mx_policy.py","dx_task.py")
COST=25
ZERO8=np.zeros((8,6))
MODES=("nominal","affine","lag","memory")
HELD=("rate","play","switch")
TRAINING=MODES+HELD

def blueprint(seed,i):
    # All are offered to a controller as the same reference, not future responses.
    rng=np.random.default_rng([seed,i,723])
    sign=rng.choice([-1.,1.])
    rise=rng.choice([400,450,500])
    width=rng.uniform(.82,1.12,size=6)
    path=sign*width*np.array([.081,-.057,.071,-.040,.049,-.047])
    return path,rise

def make_ref(q,path,rise):
    t=np.arange(2400)
    return q+(ramp(t,500,rise)-ramp(t,1400,rise))[:,None]*path

def tip_ref(geo,ref):
    ticks=np.r_[np.arange(0,2400,5),2399]
    p=np.stack([geo.terms(ref[j])[-1]for j in ticks])
    return np.stack([np.interp(np.arange(2400),ticks,k)for k in p.T],axis=1)

def history_commands(q,g,probe):
    assert probe in (0,1)
    u=np.tile(q,(10,1))
    if probe:
        # Fixed balanced pulse, all preparations count. Last 150ms left for recovery.
        a=np.array([.006,-.006,.006,.008,-.008,.008])
        u[4]+=a;u[5]-=a
    return u

def noise(seed,i):
    eta=np.random.default_rng([seed,i,464]).normal(size=(N+1,12))*NOISE
    eta[0]*=0.
    return eta

def templates(q,u):
    # This bank depends only on the predefined initial pose and probe; reuse across drivers.
    v=[]
    for m in np.arange(9)/10:
        s=Arm(q,np.zeros((2,6)),float(m))
        trace=s.step(np.repeat(u,50,axis=0),env_for(0,500))
        v.append(np.vstack([trace[50::50,OBS],s.x[OBS]]))
    return np.asarray(v)

def mass_estimate(y,bank):
    assert y.shape==(10,12)
    loss=np.sum(((bank-y)/np.repeat([.008,.35],6))**2,(1,2))
    z=np.exp(-.1*(loss-loss.min()))
    return (z@np.arange(9)/10)/z.sum()

def ff(geo,ref,m,prev):
    # The same analytic inverse-dynamics baseline as MX, bank fitted to the actual prefix.
    h=Brake(geo,"lead",ref,true_mass=m)
    h.last=prev.copy()
    return np.array([h.act(t,geo.q0,geo.g0/plant.KT,None)[0]for t in range(500,2400,50)])

def common(seed,i,probe):
    q,_,_=draw(seed,i)
    geo=Geometry(q)
    ref=make_ref(q,*blueprint(seed,i))
    u=history_commands(q,geo,probe)
    bank=templates(q,u)
    return geo,ref,u,bank,tip_ref(geo,ref),noise(seed,i)

def prelude(shared,sim,family):
    geo,ref,u,bank,target,eta=shared
    e=environment(N*50+1,family)
    a=sim.step(np.repeat(u,50,axis=0),e[:500])
    y=np.vstack((a[50::50,OBS],sim.x[OBS]))+eta[1:11]
    m=mass_estimate(y,bank)
    ff0=ff(geo,ref,m,u[-1])
    sent=np.vstack((u,ff0[:P-10+1]))
    b=sim.step(np.repeat(sent[10:P],50,axis=0),e[500:CUT])
    past=np.vstack((a,b))
    obs=np.vstack((past[::50,OBS],sim.x[OBS]))+eta[:P+1]
    assert np.array_equal(y,obs[1:11])
    # No truth, sensor noise, seed, family label or estimate of future feedback in packet.
    packet=dict(q=geo.q0.copy(),obs=obs,u=sent,base=ff0[P-10+1:],goal=ref[LIVE::50],
                m0=np.asarray(m),xyz=target[LIVE:],prepare_goal=target[:LIVE])
    assert len(packet["base"])==L
    return packet,past,e[CUT:],eta[P+1:N,:6]

def init(seed,i,family,probe=0,sub=2,shared=None):
    if shared is None:shared=common(seed,i,probe)
    sim=case(seed,i,family,sub)
    d,past,e,noiseq=prelude(shared,sim,family)
    return d,sim,sim.state(),past,e,noiseq

def issue(d,sim,snapshot,e,noiseq,change=ZERO8,feedback=.18,full=True):
    """Physical simulator for execution. Estimates can use feedback but no future noise."""
    sim.restore(snapshot)
    old=d["u"][-1]
    v=[sim.step(old,e[:50])]
    tape=[old]
    flags=[]
    for j,(b,r)in enumerate(zip(d["base"],d["goal"])):
        now=sim.x[12:18]
        if noiseq is not None:now=now+noiseq[j]
        new=b+feedback*(r-now)
        if j<len(change):new+=change[j]
        old,c=clip_command(new,old,d["q"])
        flags.append(c);tape.append(old)
        v.append(sim.step(old,e[50*(1+j):50*(2+j)]))
    if full:v.append(sim.step(old,e[50*T:50*T+1]))
    return np.concatenate(v),np.stack(tape),np.asarray(flags)

def tail_metrics(trace,xyz):
    assert len(trace)==len(xyz)
    err=np.sum((trace[:,44:47]-xyz)**2,1)
    return np.r_[1e3*np.sqrt(np.mean(err)),rms(trace[:,24:30],0),rms(trace[:,32:38],0),trace[:,59:71].max(0)]

def costs(d,v,past=None):
    # v starts with the committed interval. The scored three windows start AFTER it.
    windows=[tail_metrics(v[50:50*(j+1)],d["xyz"][:50*j])for j in WINS]
    if past is not None:
        windows.append(tail_metrics(np.vstack([past,v[:50*T]]),np.vstack((d["prepare_goal"],d["xyz"]))))
    return np.stack(windows)

def labels(v):
    assert v.shape==(T*50+1,92)
    frames=v[:-1].reshape(T,50,-1)
    ends=v[50::50]
    # q, current, joint speed, shaft torque, reaction force, peaks, RMSs, tip position.
    return np.column_stack((ends[:,OBS],ends[:,18:24],ends[:,32:38],ends[:,87:90],
                            frames[:,:,59:71].max(1),rms(frames[:,:,np.r_[24:30,32:38]],1),ends[:,44:47]))

def law_set(seed,i):
    rng=np.random.default_rng([seed,i,1154])
    a=rng.uniform(-1,1,(D,6))*rng.uniform(.002,.007)
    b=rng.normal(0.,.002,(D,6)).clip(-.005,.005)
    c=np.sin(np.arange(1,9)[:,None]*np.pi/9)*rng.uniform(-.004,.004,6)
    # First pair with predeclared command law; other pairs both driven by the branch's sensors.
    return np.stack([ZERO8,a,ZERO8,a,-a,b,-b,c]),np.array([0.,0.,.18,.18,.18,.18,.18,.18])

def features(d):
    q=d["q"]
    g=Geometry(q)
    A=assemble(g)
    mat,K=state_matrices(A,Z)
    obs=d["obs"]
    x,r=filter_history(obs[None,:,:6]-q,obs[None,:,6:],d["u"][None]-q,g.g0,mat,K)
    return dict(filt=x[0],res=r[0],mat=mat,g0=g.g0,J=g.J0,tip=g.p0)

def run_one(seed,i,family,probe,shared):
    d,sim,s,past,e,noiseq=init(seed,i,family,probe,shared=shared)
    ctrl,fb=law_set(seed,i)
    Ys=[];Us=[];Cs=[];clip=[];sats=[]
    for a,w in zip(ctrl,fb):
        v,u,f=issue(d,sim,s,e,noiseq,a,w)
        Ys.append(labels(v))
        Us.append(u)
        Cs.append(costs(d,v,past))
        clip.append(f)
        sats.append(v[:-1,71].max())
        if len(Ys)==1:first=v[:50].copy()
        else:assert np.array_equal(first,v[:50])
    private=program(seed,i,family)
    q,delta,m=draw(seed,i)
    prm=np.r_[m,delta.ravel(),private[0].ravel(),private[1]]
    keep={k:t for k,t in d.items()if k not in ("xyz","prepare_goal")}
    xs=dict(**keep,**features(d),changes=ctrl,gain=fb)
    ys=dict(Y=np.stack(Ys),U=np.stack(Us),C=np.stack(Cs),clipped=np.array(clip),saturated=np.array(sats),
            latent=prm,state0=s[0],initial=np.r_[first[0,32:38],first[0,87:90]])
    return xs,ys

def pair(seed,i):
    rng=np.random.default_rng([seed,i,2294])
    return (rng.choice(MODES[:2]),rng.choice(MODES[2:]))

def pack(rows):
    return {k:np.stack([row[k]for row in rows])for k in rows[0]}
