"""Axial pull against a guided passive spring. Controller menus have no access to hidden actuator corrections."""
from common import *
import engine26 as e, sixplant as a, sense26 as s
import sys

# Times in ms. All plans start at the same gravity-compensated rest pose.
HOLD=slice(1100,3100)
T=4100
KSPRING=1500.
DAMPING=10.
LEVELS=np.array([.5,.65,.80,.9,1.,1.10,1.22,1.38,1.6])
LINE=np.arange(6)
TEAM=np.array([0,2,5,6,7,8])
COLUMNS="f20_N min_N mean_N peak_N peak_current_fraction peak_torque_fraction rms_fraction stroke_mm transverse_mm rotation_rad joint_violation clip_fraction return_mm unload_speed_rad_s end_speed_rad_s I2t_max_A2s limiting_axis".split()

def ramp(start,duration):
    r=np.clip((np.arange(T)-start)/duration,0.,1.)
    return r*r*(3-2*r)

POSE=ramp(0,400)-ramp(3550,350)
LOAD=ramp(400,500)-ramp(3100,450)

def static(sim,q,axis):
    p=sim.nominal
    _,g,_,J,x=a.terms(p.model,p.data,q,np.zeros(6))
    # Reaction on the robot is +axis*F; moving against it stretches the tether.
    arm=J.T@axis
    available=(.78*a.CAP+np.sign(arm)*g)/np.maximum(abs(arm),1.e-9)
    return float(available.min()),J,g,x

def fixpoint(sim,q,goal,axis):
    p=sim.nominal
    for _ in range(5):
        bound,J,g,x=static(sim,q,axis)
        if np.linalg.norm(goal-x)<1e-7:break
        q=q+J.T@np.linalg.solve(J@J.T+1e-7*np.eye(3),goal-x)
    bound,J,g,x=static(sim,q,axis)
    return q,bound,J,g,float(np.linalg.norm(goal-x))

def make_menu(sim,axis,seed,i):
    rng=np.random.default_rng([seed,i,905])
    p=sim.nominal;q=p.q0
    cap,J,_,tip=static(sim,q,axis)
    P=np.eye(6)-np.linalg.pinv(J)@J
    small=.001*np.eye(6)
    grad=np.array([static(sim,q+h,axis)[0]-static(sim,q-h,axis)[0] for h in small])
    line=P@grad
    if np.linalg.norm(line)<1e-7:line=P[:,np.argmax(np.linalg.norm(P,axis=0))]
    line/=np.linalg.norm(line)
    lo,hi=p.model.jnt_range.T
    def propose(delta):
        z,limit,j,g,resid=fixpoint(sim,q+delta,tip,axis)
        if resid>1e-5 or np.any(z<lo+.02) or np.any(z>hi-.02) or np.linalg.norm(z-q)>.55:return None
        rot=p.data.body("link6").xmat
        angle=np.arccos(np.clip((rot@sim.rotation-1)/2,-1.,1.))
        if angle>.48:return None
        return z,limit
    line_bank=[q]
    for scale in (.09,.18,.27,.36,.45):
        ans=propose(scale*line)
        line_bank.append(q if ans is None else ans[0])
    bank=[]
    for v in rng.normal(size=(96,6)):
        h=P@v
        cand=propose(h*rng.uniform(.12,.50)/np.linalg.norm(h))
        if cand is not None:bank.append(cand)
    chosen=[]
    for z,limit in sorted(bank,key=lambda x:-x[1]):
        if min(np.linalg.norm(z-v) for v in line_bank+chosen)>.07:chosen.append(z)
        if len(chosen)==3:break
    while len(chosen)<3:chosen.append(line_bank[1+len(chosen)*2])
    return np.array(line_bank+chosen),np.clip(cap,10.,45.)*LEVELS

def schedule(sim,pose,axis,F):
    p=sim.nominal
    def command(q,J,g,load):
        torque=g-J.T@axis*load
        return q+(torque-p.gravity)*(1/a.K+1/a.KP)
    _,j,g,_=static(sim,pose,axis)
    rest=command(pose,j,g,0.)
    q,limit,j,g,res=fixpoint(sim,pose,p.tip0-axis*(F/KSPRING),axis)
    loaded=command(q,j,g,F)
    cmd=p.q0+POSE[:,None]*(rest-p.q0)+LOAD[:,None]*(loaded-rest)
    check(np.isfinite(cmd).all(),"plan")
    geometric=(res<1.e-5 and (q>=p.model.jnt_range[:,0]).all() and (q<=p.model.jnt_range[:,1]).all() and F<=limit)
    return cmd,bool(geometric)

def evaluate(sim,trace,axis):
    p=sim.nominal
    force=trace[HOLD,45]
    sm=np.cumsum(np.r_[0.,force])
    f20=((sm[20:]-sm[:-20])/20).min()
    dt=trace[:,42:45]-p.tip0
    stroke=np.linalg.norm(dt,axis=1)
    lateral=np.sqrt(np.maximum(0,(dt**2).sum(1)-(dt@axis)**2))
    q=trace[:,12:18];speed=np.linalg.norm(trace[:,18:24],axis=1)
    I=trace[:,24:30]
    Imax=abs(I).max(0)/a.IMAX
    tau=abs(trace[:,30:36]).max(0)/a.CAP
    rms=np.sqrt((I[HOLD]**2).mean(0))/a.IMAX
    violation=((q<p.model.jnt_range[:,0])|(q>p.model.jnt_range[:,1])).any()
    clip=(abs(trace[:,36:42])>a.CAP).any(1).mean()
    return np.array([f20,force.min(),force.mean(),trace[:,45].max(),Imax.max(),tau.max(),rms.max(),
       stroke.max()*1000,lateral.max()*1000,trace[:,46].max(),float(violation),clip,stroke[-1]*1000,
       speed[3100:].max(),speed[-1],(I**2).sum(0).max()*.001,np.argmax(np.maximum.reduce([Imax,tau,rms/.78]))])

def feasible(x,margin=0.):
    return ((x[...,4]<=1-margin)&(x[...,5]<=1-margin)&(x[...,6]<=.78-margin)&(x[...,7]<=65)&
           (x[...,8]<=25)&(x[...,9]<=.55)&(x[...,10]==0)&(x[...,11]==0)&(x[...,12]<=10)&
           (x[...,13]<=3.5)&(x[...,14]<=.5)&(x[...,0]>=1.0))

def run(sim,params,cmd,axis,sub,release=T,delay=None):
    wire=np.r_[axis,KSPRING,DAMPING]
    return evaluate(sim,sim.run(params,cmd,sub=sub,wire=wire,release=release,delay=delay),axis)

def pilot(i):
    seed=368000
    load,q,n,theta,_,_=s.parent(seed,i)
    sim=e.Simulator(load,q)
    poses,levels=make_menu(sim,n,seed,i)
    print("pilot",i,load,"postures",len(np.unique(poses,axis=0)),"N",levels.round(1),flush=True)
    for ix in (0,5,6):
        table=np.stack([run(sim,theta,schedule(sim,poses[ix],n,F)[0],n,2) for F in levels])
        print(ix,"valid",feasible(table).astype(int),"tension",table[:,0].round(1),
              "high",table[-1].round(3),flush=True)
if __name__=="__main__":
    verify()
    for i in range(8):pilot(i)
