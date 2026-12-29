"""Additional synthetic risk task. No human, device, thermal rating or hardware command.
Hold a Cartesian point while an elastic tether ramps up. Orientation is free by construction.
"""
from dx_contactplan import *
from dx_shift import load_hard
from dx_realtime import decide as choose_model

TETHER_FILES=PPLAN+("dx_tether.py",DIR/"dxshift/weights/done.json",DIR/"dxguard2/weights/done.json")
ACH=1000
EARLIEST=1500
END=4400
BREAK=3100
LEVEL=.85
SHOCK_NAMES=("normal","drop")
def tether_line(seed,i):
    rng=np.random.default_rng([seed,i,675])
    a=rng.uniform([.25,-.64,-1.],[1.,.64,-.36]);a/=np.linalg.norm(a)
    demand=rng.uniform(6.,10.)if (i//4)%2==0 else rng.uniform(12.,17.)
    return a,demand

def load_ref(demand):
    t=np.arange(END+1)
    return 4.*ramp(t,100,790)+(demand-4.)*ramp(t,1210,1370)-demand*ramp(t,BREAK,610)

def tether_env(target,axis,center,geo,k,damper,mode):
    # Endpoint travel is programmed in the fixture. The true k and c and any release are hidden.
    travel=target/700.+axis@(center-geo.p0)
    e=env_for(3,END,k=k,c=damper)
    e[:,9:12]=axis;e[:,12]=travel[:-1];e[:,13]=np.diff(travel)*1000.
    if mode=="drop":e[BREAK:,3:5]=0.
    return e

def sensor(geo,pair,m,y,axis):
    _,g,_,J,p=geo.terms(y[:6])
    h=plant.terms(pair[0],pair[1],y[:6],ZERO8[0])[1]
    bias=g+(h-g)*(m/.3)
    d=axis@J
    F=d@(bias-plant.KT*y[6:])/(d@d+1.e-8)
    return float(F),p

class Resist:
    def __init__(self,geo,calibration,axis,reference,last,initial):
        self.geo=geo;self.axis=axis;self.reference=reference
        wt=plant.robot(.3)
        self.pair=wt,mj.MjData(wt)
        self.q=initial[:6].copy()
        self.center=geo.terms(self.q)[-1]
        self.z=calibration.copy()
        self.mass=.39+.21*calibration[0]
        self.compliance=1./plant.K+1./(plant.KP*(1.+.18*calibration[1:7]))
        self.g0=self.terms(self.q)[0]
        self.start=last.copy();self.last=last.copy()
        self.acc=0.;self.prior=0.;self.stop=False
    def terms(self,q):
        _,base,_,J,p=self.geo.terms(q)
        g=plant.terms(self.pair[0],self.pair[1],q,ZERO8[0])[1]
        return base+(g-base)*(self.mass/.3),self.axis@J,p
    def snapshot(self):
        return self.last.copy(),float(self.acc),float(self.prior),bool(self.stop)
    def restore(self,h):
        self.last=h[0].copy();self.acc=h[1];self.prior=h[2];self.stop=h[3]
    def step(self,y,t,qgoal,aux=None):
        v,pos=sensor(self.geo,self.pair,self.mass,y,self.axis)
        # A drop may only be detected in received feedback. No knowledge of future release.
        if self.prior>4. and v<.24*self.prior and self.reference[t]>.5*self.prior:
            self.stop=True
        self.prior=max(0.,v)
        fd=0. if self.stop else self.reference[t]
        self.acc=0. if self.stop else np.clip(self.acc+.23*(fd-np.clip(v,-2.,28.)),-3.,3.)
        amount=max(0.,fd+self.acc)
        gravity,j,_=self.terms(qgoal)if aux is None else aux
        u=self.start+(qgoal-self.q)+self.compliance*(gravity-self.g0-j*amount)
        u+=.13*(self.geo.invJ(self.geo.terms(y[:6])[3])@(self.center-pos))
        cmd,flag=clip_command(u,self.last,self.geo.q0,radius=.32,slew=.036)
        self.last=cmd
        return cmd,float(v),flag

def preparation(seed,i,law):
    # Go through the same free-space movement and calibration. Do not start any pose change here.
    common0=common(seed,i,0)
    g=common0[0]
    d,o,s,past,e,n=prefix9(seed,i,law,0,common0)
    hist,sent,_=issue(d,o,s,e,n,full=False)
    cal=filter_bank(d,compile_geo(d),g,True)
    z,j=choose_model(compact(cal),"hard")
    base=np.vstack((d["u"][:P],sent))
    axis,demand=tether_line(seed,i)
    ref=load_ref(demand)
    rng=np.random.default_rng([seed,i,691])
    noise0=rng.normal(size=(END//50,12))*NOISE
    policy=Resist(g,z,axis,ref,base[-1],o.x[OBS]+noise0[0])
    spring=float(rng.uniform(540.,900.));damper=float(rng.uniform(6.,15.))
    env=tether_env(ref,axis,policy.center,g,spring,damper,"normal")
    u=[];y=[];a=[];force=[];flags=[]
    for t in range(0,EARLIEST,50):
        obs=o.x[OBS]+noise0[t//50]
        cmd,f,lim=policy.step(obs,t,policy.q)
        step=o.step(cmd,env[t:t+50])
        a.append(step);y.append(obs);u.append(cmd);force.append(f);flags.append(lim)
        if t==ACH:snapshot=policy.snapshot()
    packet=dict(d=d,axis=axis,ref=ref,demand=demand,policy=policy,history=np.stack(y)[:ACH//50+1],
       issued=np.stack(u)[:ACH//50+1],state=snapshot,force=np.array(force)[:ACH//50+1],base=base,
       theta=z,mode=j,bank=cal)
    truth=dict(initial=o.state(),policy=policy.snapshot(),history=np.vstack(a),noise=noise0,actual=o,
               env=env,flags=np.array(flags))
    policy.restore(snapshot)
    return packet,truth

def family_poses(h,radius=.21):
    # For an orientation-free task point, these are continuous, finite motions in redundant coordinates.
    q=h.q;g=h.geo
    _,_,_,J,start=g.terms(q)
    _,_,vt=np.linalg.svd(J)
    null=vt[3:]
    candidates=[q.copy()]
    lo,hi=g.model.jnt_range.T
    for p in null:
        for factor in (1.,-1.,.52,-.52):
            z=g.ik(start,q+radius*factor*p)
            if not ((z>lo+.03)&(z<hi-.03)).all():continue
            if max(abs(z-g.q0))>.25:continue
            if np.linalg.norm(g.terms(z)[-1]-start)<2.e-6:candidates.append(z)
    return np.stack(candidates)

def run_path(h,q1):
    t=np.arange(EARLIEST,END,50)
    # Remain in the adapted configuration until unloading is complete.
    progress=ramp(t,EARLIEST-25,1000.)-ramp(t,3750,600.)
    q=np.stack([h.geo.ik(h.center,h.q+w*(q1-h.q))for w in progress])
    terms=[h.terms(x)for x in q]
    return q,terms

def equilibrium(h,poses):
    rows=[]
    for q in poses:
        b,j,p=h.terms(q)
        effort=b-j*h.reference.max()
        rows.append(np.max(abs(effort)/plant.CAP))
    return np.array(rows)

def continue_pull(packet,obj,initial,ctrl,env,q1,noise0=None,prepared=None):
    h=packet["policy"]
    h.restore(ctrl);obj.restore(initial)
    path,terms=run_path(h,q1)if prepared is None else prepared
    v=[];u=[];a=[]
    for k,t in enumerate(range(EARLIEST,END,50)):
        y=obj.x[OBS].copy()
        if noise0 is not None:y+=noise0[t//50]
        cmd,f,clip=h.step(y,t,path[k],terms[k])
        a.append([f,clip,h.stop]);u.append(cmd)
        v.append(obj.step(cmd,env[t:t+50]))
    return np.vstack(v),np.stack(u),np.array(a)

def pull_metrics(packet,v,data):
    h=packet["policy"]
    ticks=np.arange(EARLIEST,END)
    high=(ticks>=2580)&(ticks<BREAK)
    before=ticks<BREAK;after=ticks>=BREAK
    p=v[:,44:47]-h.center
    force=v[:,50];ref=h.reference[ticks]
    limits=plant.CAP/plant.KT
    ratio=v[:,59:65]/limits
    reserve=ratio[before].max(0)
    peaks=abs(v[:,38:44])/plant.CAP
    trigger0=np.flatnonzero(ratio[before].max(1)>=LEVEL)
    band=(ticks>=BREAK)&(ticks<BREAK+500)
    ranges=h.geo.model.jnt_range
    limit_break=((v[:,12:18]<ranges[:,0])|(v[:,12:18]>ranges[:,1])).any()
    return dict(load=float(np.max(reserve)),early_speed=float(np.max(np.linalg.norm(v[band,18:24],axis=1))),
       initial_speed=float(np.linalg.norm(v[0,18:24])),error_end_mm=float(1000.*np.linalg.norm(p[-1])),
       out_of_range=int(limit_break),bottleneck=int(np.argmax(reserve)),prepeak=reserve,
       request=float(peaks[before].max()),saturated=int(v[before,71].sum()),alarm=int(bool(len(trigger0))),
       onset=int(trigger0[0]+EARLIEST if len(trigger0)else END),full=float(ratio.max()),
       moved_mm=float(1000.*np.max(np.linalg.norm(p[before],axis=1))),
       point_mm=float(1000.*rms(np.linalg.norm(p[high],axis=1))),
       lateral_mm=float(1000.*rms(np.linalg.norm((p-(p@h.axis)[:,None]*h.axis)[high],axis=1))),
       tension=float(force[high].mean()),force_rms=float(rms((force-ref)[before])),
       sustained=float(np.mean(force[high]>=.90*ref[high])),release=float(np.max(np.linalg.norm(v[after,18:24],axis=1))),
       recoil_mm=float(np.max(np.linalg.norm(p[after],axis=1))*1000.),clip=int(data[:,1].sum()),
       latched=int(data[:,2].any()),effort=np.r_[rms(v[:,24:30],0),rms(v[:,32:38],0),v[:,59:71].max(0)])

def evaluate_path(packet,actual0,q1,mode="normal"):
    e=actual0["env"].copy()
    if mode=="drop":e[BREAK:,3:5]=0.
    y,u,v=continue_pull(packet,actual0["actual"],actual0["initial"],actual0["policy"],e,q1,actual0["noise"])
    return pull_metrics(packet,y,v)
