"""Four independent questions on one six-axis plant. Protocol definitions and sensors."""
from dataclasses import dataclass
from mx_core import *
Z=np.array([0.,0.,1.])
ZERO=np.zeros(6)

@dataclass
class Trial:
    task:str
    q0:np.ndarray
    delta:np.ndarray
    mass:float
    e:np.ndarray
    target:np.ndarray   # requested tip position, force/axis magnitude
    ref:np.ndarray      # scheduled nominal joint path
    axis:np.ndarray
    start:int
    stop:int
    case:str

    def arm(self,sub=2):
        return Arm(self.q0,self.delta,self.mass if self.task=="brake" else 0.,sub=sub)

def schedule(task,q0,delta,mass,case,k=900.,sign=1.):
    """No real robot command. The four different task goals cannot be added as one score."""
    geo=Geometry(q0)
    n=dict(brake=2400,lift=3600,pad=3800,pull=3700)[task]
    t=np.arange(n);r=np.tile(q0,(n,1))
    target=np.zeros((n,4));target[:,:3]=geo.p0
    axis=Z.copy()
    if task=="brake":
        # Includes a fixed dwell before re-targeting, then a return to the common start.
        e=env_for(0,n)
        path=np.array([.081,-.057,.071,-.040,.049,-.047])*sign
        rise=ramp(t,500,case)-ramp(t,1400,case)
        r+=path*rise[:,None]
        start,stop=500,2400
        # Reference sampled by the controller at 50ms; a smooth cubic path for scoring.
        # Interpolate target FK densely on a 5ms grid to avoid 2400 MJ calls per rollout.
        u=np.r_[np.arange(0,n,5),n-1]
        pos=np.array([geo.terms(r[j])[-1] for j in u])
        for d in range(3):target[:,d]=np.interp(t,u,pos[:,d])
    elif task=="lift":
        # Guide along z. Object equilibrium at t=0. Change surface only while raised.
        plane=geo.p0[2]+9.81*mass/k
        e=env_for(2,n,plane,k,15.)
        e[:,5:9]=[mass,1800.,13.,1.]
        if case=="lower":
            e[1600:,2]-=.048
        elif case!="same":raise ValueError(case)
        # Reach the same hand position. Distinct support force is NOT a task command.
        dz=.040*ramp(t,400,850)-.040*ramp(t,2000,850)
        target[:,2]+=dz
        for i in range(0,n,PERIOD):
            r[i:i+PERIOD]=geo.ik(target[i,:3],q0)
        start,stop=2000,n
    elif task=="pad":
        e=env_for(1,n,geo.p0[2],k,5.)
        target[:,3]=2*ramp(t,0,600)
        e[:,1]=mass*9.81*ramp(t,900,450)
        if case=="handover":e[:,1]*=1-ramp(t,2400,400)
        elif case!="carry":raise ValueError(case)
        start,stop=2400,n
    elif task=="pull":
        # Opposing a guided elastic tether. Load direction known; future anchor motion hidden.
        axis=np.array([.78,sign*.26,.57]);axis/=np.linalg.norm(axis)
        e=env_for(3,n,k=k,c=9.)
        e[:,9:12]=axis
        s=np.arange(n+1)
        travel=.008*ramp(s,300,500)+.018*ramp(s,1150,1000)
        # Kinematics of the remote anchor are identical before the release boundary.
        if case=="normal":
            travel*=1-ramp(s,2700,450)
        elif case=="drop":
            e[2700:,3:5]=0.
        else:raise ValueError(case)
        e[:,12]=travel[:-1]
        e[:,13]=np.diff(travel)*1000
        target[:,3]=(4*ramp(t,300,500)+8*ramp(t,1150,1000))*(1-ramp(t,2700,450))
        start,stop=2150,2700
        mass=0.
    else:raise ValueError(task)
    assert np.all(np.isfinite(r))
    return Trial(task,q0,delta,float(mass),e,target,r,axis,start,stop,str(case))

def record(tr,policy,sub=2,save_full=False):
    """Read current q and i, issue u, integrate. No qdot, hidden servo, or future sensor passed."""
    arm=tr.arm(sub)
    us=[];flags=[];traces=[];notes=[]
    for t in range(0,len(tr.e),PERIOD):
        q=arm.x[12:18].copy()
        current=arm.x[24:30].copy()
        seen=None
        if policy.sensor:
            # Additional sensor permission available only in the named force-input arms.
            e=tr.e[t]
            _,_,_,j,p=arm.geo.terms(q)
            if tr.task=="pad":
                d=e[2]-p[2]
                seen=max(0.,d*e[3]-e[4]*(j[2]@arm.x[18:24])) if d>0 else 0.
            elif tr.task=="lift":
                seen=e[8]*(e[6]*(p[2]-arm.x[30])+e[7]*(j[2]@arm.x[18:24]-arm.x[31]))
            elif tr.task=="pull":
                stretch=e[12]+tr.axis@(arm.geo.p0-p)
                seen=max(0.,e[3]*stretch+e[4]*(e[13]-tr.axis@j@arm.x[18:24])) if stretch>0 else 0.
            else:raise ValueError(tr.task)
        u,limit,note=policy.act(t,q,current,seen)
        assert u.shape==(6,) and np.isfinite(note).all()
        z=arm.step(u,tr.e[t:t+PERIOD])
        us.append(u);flags.append(limit);notes.append(note)
        traces.append(z)
    a=np.concatenate(traces)
    # t_k is a pre-command observation. Last sample boundary is deliberately excluded from labels.
    low=a[::PERIOD]
    high=a.reshape(len(low),PERIOD,-1)
    data=dict(q=low[:,12:18],i=low[:,24:30],u=np.array(us),vel=low[:,18:24],
              tau=low[:,32:38],tip=low[:,44:47],f=low[:,50:53],ext=low[:,54:57],
              peak=high[:,:,59:71].max(1),request=high[:,:,71].max(1),force_peak=high[:,:,57].max(1),
              goal=tr.target[::PERIOD],note=np.array(notes),clip=np.array(flags,dtype=np.int8))
    if save_full:return a,data
    return data

def rms(x,axis=None):
    return np.sqrt(np.mean(x*x,axis=axis))

def score(tr,a,data):
    """Physical outputs. Do not count a hidden load as an independent hardware reference."""
    q0=tr.q0;task=tr.task
    err=(a[:,44:47]-tr.target[:,:3])*1e3
    dist=np.linalg.norm(err,axis=1)
    eF=a[:,50]-tr.target[:,3]
    span=slice(tr.start,tr.stop)
    def win(x):return x[span]
    units=plant.IMAX
    tau_bound=plant.CAP
    lo,hi=plant.robot(0.).jnt_range.T
    limit=(a[:,12:18]<lo)|(a[:,12:18]>hi)
    row=dict(task=task,case=tr.case,mass=tr.mass,k=tr.e[0,3],
             xyz_mm=rms(win(dist)),xy_mm=rms(np.linalg.norm(win(err[:,:2]),axis=1)),
             z_mm=rms(win(err[:,2])),end_mm=dist[-1],
             press_N=rms(win(eF)),peak_N=win(a[:,57]).max(),
             zero_ms=(win(a[:,50])<1e-6).sum(),
             overshoot_N=max(0.,(win(a[:,57])-win(tr.target[:,3])).max()),
             clips=data["clip"].sum(),sat_ms=a[:,71].sum(),limit_ms=limit.any(1).sum(),
             speed=np.linalg.norm(a[:,18:24],axis=1).max(),
             rotation_rad=a[:,53].max(),travel_mm=1e3*np.linalg.norm(a[:,44:47]-a[0,44:47],axis=1).max())
    for key,b in (("all",a),("win",win(a))):
        for label,x,pk,bound in (("I",b[:,24:30],b[:,59:65],units),("T",b[:,32:38],b[:,65:71],tau_bound)):
            for metric,vals in (("rms",rms(x,0)),("peak",pk.max(0))):
                for j,v in enumerate(vals):row[f"{key}_{label}{j+1}_{metric}"]=v
                row[f"{key}_{label}_{metric}_frac"]=max(vals/bound)
                row[f"{key}_{label}_{metric}_axis"]=np.argmax(vals/bound)+1
    if task=="brake":
        turn=500+int(tr.case);end=1400+int(tr.case)
        direction=tr.target[turn,:3]-tr.target[0,:3]
        direction/=np.linalg.norm(direction)
        row.update(mass_est_kg=data["note"][-1,0],stop_mm=rms(dist[end:]),stop1_mm=rms(dist[turn:1400]),
                   overrun_mm=max(0.,(err[turn:1400]@direction).max(),(-err[end:]@direction).max()),
                   settle_ms=max(np.flatnonzero(dist[end:]>1.0)+1,default=0))
    if task=="lift":
        last=a[3200:]
        obs=data["note"][:,0]
        row.update(lift_mm=rms(dist[400:1600]),air_N=a[1400:1600,51].mean(),return_N=last[:,51].mean(),
                   return_table_N=last[:,52].mean(),touch_ms=min(np.flatnonzero(a[2000:,52]>.05)+2000,default=-1),
                   H_mae_N=np.mean(abs(obs[40:]-data["f"][40:,1])),
                   first16_table_N=a[1550:1600,52].max(),
                   balance_N=abs(tr.mass*(np.diff(a[:,31])*1e3+9.81)-a[:-1,72]-a[:-1,73]).max())
    if task=="pad":
        row.update(estimated_N=rms(data["note"][48:,0]-tr.e[2400::50,1]),
                   first_peak_N=a[:2400,57].max(),prior_rms_N=rms(eF[1600:2400]),
                   maxdef_mm=abs(win(err[:,2])).max())
    if task=="pull":
        axis=tr.axis
        side=err-np.outer(err@axis,axis)
        row.update(min20_N=np.convolve(win(a[:,50]),np.ones(20)/20,mode="valid").min(),
                   side_mm=np.linalg.norm(side,axis=1).max(),
                   vexit=np.linalg.norm(a[2700:,18:24],axis=1).max(),
                   rebound_mm=np.linalg.norm(a[2700:,44:47]-a[2700,44:47],axis=1).max()*1e3,
                   ramp_N=rms(eF[800:2150]),holdspeed=np.linalg.norm(a[2150:2700,18:24],axis=1).max())
    return row
