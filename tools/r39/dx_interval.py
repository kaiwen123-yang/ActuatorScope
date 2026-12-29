"""Observation, delayed hold, and independent nonlinear confirmation for horizon control."""
from dx_horizon import *
from dx_split import SplitObserver,MASKED
from dx_cache import CachedReadout,cache_models,CACHE_FILES
INTERVAL_FILES=HORIZON_FILES+CACHE_FILES+("dx_interval.py","mx_dxcache.py",DIR/"dxcache/weights/done.json")
SENSORS=("static","local","attention")

def initialize_h(tr,z,j,first,weights=None,sub=2):
    assert first in STARTS
    ref=tr["ref"];geo=tr["geo"];o=tr["sim"]
    o.restore(tr["initial"]);o.sub=sub
    alt=Delayed(tr,z,j,"static",None,BASE_GAINS)
    sim=SplitObserver(tr,z,j)if weights is not None else None
    if sim is not None:net=CachedReadout("gate_features",weights)
    record=[];sensed=[];issued=[];marked=[]
    for k in range(first):
        y=o.x[OBS]+tr["noise"][k]
        if sim is not None:
            r=sim.read(k,y,alt.last,alt.integral)
            x=r["x"].copy();x[list(MASKED)]=0.
            query=dict(x=x,prior=r["base"][:14],signal=y[6:],tare=ref["amp0"],static=r["mechanics"][3:4],
                    split=r["split"],aux=r["aux"],act=np.zeros(34),forecast=np.zeros((4,16)))
            state,_,_=net.forward(query)
            J=geo.terms(y[:6])[3]
            w=J[2]@r["base"][2:8]
            sensed.append([r["p"][2],w,w,J[2]@state[2:8],r["mechanics"][3],r["aux"][23],state[0]])
        cmd,flag,_=alt.act(k,y)
        marked.append(flag);issued.append(cmd.copy())
        record.append(o.step(cmd,tr["real"][k*50:(k+1)*50]))
    # All past measurements stop at k=first-1. Propagate the last committed 50 ms before editing.
    packet=dict(start=first,ref=ref,mass=alt.mass,preview=alt.preview,I=alt.integral,
                last=alt.last.copy(),next=alt.committed.copy(),co=expansion_by_stamp(ref,first),
                geometry=geo,readings=np.asarray(sensed),sensor=sim,coef=z,mode=j)
    receipt=dict(actual=o.state(),prefix=np.vstack(record),commands=np.stack(issued),clip=marked)
    return packet,receipt

def informed_model(packet,name,noise=None):
    # name may choose the readout only. Do not reveal material, unreported force or future packets.
    readings=packet["readings"]
    ref=packet["ref"]
    index=SENSORS.index(name)
    law=envelope_fit(ref["nominal"],readings[:,0],readings[:,1+index],readings[:,4+index],"observer_pair")
    param=law["model"]
    obs=packet["sensor"].filter.obs.device
    s=obs.state();old=obs.fn
    try:
        obs.fn=predicted_contact()
        obs.step(packet["last"],environments(param,50))
        x=snapshot(obs)
    finally:obs.restore(s);obs.fn=old
    p=model_vector(packet["geometry"],packet["coef"],packet["mode"],True)
    return forecast_horizon(packet,p,x,np.r_[param,0.,0.,0.],noise)

def privileged_model(tr,packet,receipt,use_noise=True):
    # Only available to the diagnostic bound, never to informed_model.
    o=tr["sim"];o.restore(receipt["actual"])
    law=tr["real"][0,2:9].copy()
    future=tr["noise"][packet["start"]:LC]if use_noise else None
    return forecast_horizon(packet,exact_motor(o),snapshot(o),law,future)

def apply_horizon(tr,packet,receipt,delta,sub=2):
    r=packet["ref"];g=tr["geo"]
    o=tr["sim"];o.restore(receipt["actual"]);o.sub=sub
    inc=packet["I"];start=packet["start"]
    assert delta.shape==(LC-start,6)
    cmd,lim=clip_command(packet["next"]+delta[0],packet["last"],r["q"])
    full=[receipt["prefix"]];sent=list(receipt["commands"]);clips=[False,*receipt["clip"][:-1],lim or receipt["clip"][-1]]
    wt=plant.robot(.3);pair=(wt,mj.MjData(wt))
    for k in range(start,LC):
        y=o.x[OBS]+tr["noise"][k]
        f,p=static_force(g,pair,packet["mass"],y)
        target=r["request"][k*50]
        if 10<=k<54:inc=float(np.clip(.992*inc+np.clip(.46*(f-target[3]),-.38,.38),-2.8,2.8))
        else:inc*=.72
        full.append(o.step(cmd,tr["real"][k*50:(k+1)*50]))
        sent.append(cmd.copy())
        if k<LC-1:
            raw=packet["preview"][k]+delta[k+1-start]+r["axis"][k+1]*inc
            raw+=.60*(r["map"][:,:2]@(target[:2]-p[:2]))
            cmd,flag=clip_command(raw,cmd,r["q"])
            clips.append(flag)
    signal=np.vstack(full)
    wire=np.stack(sent)
    assert wire.shape==(LC,6)and max(abs(np.diff(wire,axis=0)).ravel())<=.02500001
    assert abs(wire-r["q"]).max()<=.12000001 and len(clips)==LC
    edited=np.zeros(LC)
    edited[start:]=(abs(delta)>1.e-10).any(1)
    data=(signal,np.zeros(LC),np.array(clips),edited,wire)
    m=evaluate_contact(r,data);m[7:9]=0.
    return m,data

def suffix(data,first,ref):
    v=data[0]
    past=first*50
    y=v[past:];err=v[:,50]-ref["request"][:,3]
    xy=np.linalg.norm(v[:,44:46]-ref["request"][:,:2],axis=1)*1.e3
    s=slice(1000,2300)
    return np.r_[rms(err[past:]),rms(err[s]),rms(xy[past:]),rms(xy[s]),y[:,57].max(),
        y[-300:,50].max(),rms(y[:,24:30],0),rms(y[:,32:38],0),y[:,59:71].max(0),np.mean(v[s,50]<.1)]
def vectors(q,goal):
    return np.column_stack((q[:,0]-goal[:,3],(q[:,3:5]-goal[:,:2])*1.e3,q[:,12:24]))
def validate_h(seed,i,first):
    tr=trial(seed,i,C_DRIVER[i%3],C_MATERIALS[(i//3)%3])
    z,j=calibrate(tr)
    a,r=initialize_h(tr,z,j,first)
    b=privileged_model(tr,a,r)
    rng=np.random.default_rng([seed,i,first,366])
    direction=rng.uniform(-1.,1.,(8,6))
    u=temporal_basis(first)@direction
    change=.00006*u
    full,control=apply_horizon(tr,a,r,change)
    base,old=apply_horizon(tr,a,r,change*0.)
    static,measured=integrate_servo(tr,z,j,{},"static",BASE_GAINS,save_all=True)
    np.testing.assert_allclose(measured[-1],old[-1],atol=1.e-12,rtol=0.)
    truth=suffix(control,first,tr["ref"])
    start=time.perf_counter()
    p=replay_horizon(b,change,True,True)
    elapsed=1000.*(time.perf_counter()-start)
    scale=1.e-7
    plus,minus=[replay_horizon(b,change+s*scale*u,False,True)for s in (1.,-1.)]
    fd=(plus["y"][:30]-minus["y"][:30])/(2.*scale)
    analytic=p["g"]@direction.ravel()
    g0=tr["ref"]["request"][first*50:]
    dfd=(vectors(plus["history"],g0)-vectors(minus["history"],g0))/(2.*scale)
    y=p["series"]@direction.ravel()
    def rel(f,g):return float(np.linalg.norm(f-g)/max(1.e-9,np.linalg.norm(f)))
    return np.r_[abs(old[-1]-measured[-1]).max(),abs(p["history"][::50,6:12]-control[-1][first:]).max(),
         abs(p["history"][:,0]-control[0][first*50:,50]).max(),abs(p["y"][:4]-truth[:4]).max(),
         abs(p["y"][6:]-truth[6:]).max(),rel(fd[:4],analytic[:4]),rel(fd[6:18],analytic[6:18]),
         rel(dfd[:,0],y[:,0]),rel(dfd[:,1:3],y[:,1:3]),rel(dfd[:,3:],y[:,3:]),elapsed]
