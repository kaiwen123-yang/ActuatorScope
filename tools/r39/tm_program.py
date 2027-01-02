"""Synthetic arm-only feedback variants and scoring. No future, gain sign or apparatus label in an action."""
from tl_plant import (TASKS,LENGTH,CONTROL,PERIOD,NOISE,plant,law,task_axis,system,material,noise,Causal,
                     step_command,pack,play,np)
import itertools
PREP=(0.,.0016,-.0016)
ACT=tuple(itertools.product((0.,-.18,.18),(0.,-.20,.20)))
NAMES=("all","window","side0","side1","side2","side3")
def rms(x,axis=None):return np.sqrt(np.mean(x*x,axis))
def extra(x,g0,ab):
    # x contains the two most recent issued commands and current readings.
    lam,beta=ab
    torque=x[20:26]*plant.KT-g0
    return np.clip(lam*torque/plant.KP+beta*x[38:44],-.003,.003)
def score(tr,z,hits):
    win=slice(tr.start,tr.stop)
    diff=(z[:,44:47]-tr.target[:,:3])*1.e3
    d=np.linalg.norm(diff,axis=-1)
    side=np.linalg.norm(diff[:,:2],axis=-1)
    f=z[:,50]-tr.target[:,3];k=tr.task
    if k=="brake":
        a=500+int(tr.case);b=1400+int(tr.case)
        direction=tr.target[a,:3]-tr.target[0,:3];direction/=np.linalg.norm(direction)
        other=(rms(d[a:1400]),rms(d[b:]),max(0.,(diff[a:1400]@direction).max(),(-diff[b:]@direction).max()),d[-1])
    elif k=="lift":
        other=(rms(d[400:1600]),d[-1],z[2000:,52].max(),rms(side[win]))
    elif k=="pad":
        other=(z[:,57].max(),float((z[600:,50]<.1).sum()),rms(side),rms(side[win]))
    elif k=="pull":
        v=diff-np.outer(diff@tr.axis,tr.axis)
        other=(np.linalg.norm(v[win],axis=-1).max(),np.linalg.norm(z[2700:,18:24],axis=1).max(),
               np.linalg.norm(z[2700:,44:47]-z[2700,44:47],axis=-1).max()*1.e3,rms(f[800:2150]))
    else:raise ValueError(k)
    def stress(v):return np.r_[rms(v[:,24:30],0),rms(v[:,32:38],0),v[:,59:71].max(0)]
    low,high=plant.robot(0.).jnt_range.T
    limit=((z[:,12:18]<low)|(z[:,12:18]>high)).any(-1).sum()
    u=d if k in ("brake","lift")else f
    return np.r_[rms(u),rms(u[win]),other,stress(z),stress(z[win]),z[:,71].sum(),limit,hits.sum()]
def rollout(tr,profile,gain,r,i,dose,which,sub=2,rep=0,after=9):
    # Full autonomous feedback branch, retaining only the data needed for subsequent scoring.
    body=system(tr,profile,r,i,sub)
    k0=TASKS.index(tr.task);ax=task_axis(tr)
    lim=(.32,.036)if tr.task=="pull"else(.12,.025)
    policy=law(tr,CONTROL[k0],sensor=False,rate=.35)
    assert not policy.sensor
    cmd=tr.q0.copy();history=[];sent=[];hits=[];detail=[]
    ps=body.args[0][30:36].copy()
    eta=noise(r,i,LENGTH[k0],rep,after=after)
    previous=cmd.copy()
    for k in range(LENGTH[k0]):
        if k==2:body.args[0][30:36]=ps*gain
        y=np.r_[body.x[12:18],body.x[24:30]]+eta[k]
        u=cmd.copy();sent.append(u);history.append(y)
        if k+1<LENGTH[k0]:
            delta=np.zeros(6)
            if k>=after:
                lam,beta=ACT[which]
                v=y[6:]*plant.KT-policy.g.g0
                delta=np.clip(lam*v/plant.KP+beta*(u-previous),-.003,.003)
            cmd,hit=step_command(policy,k,y,u,ax,dose,lim,delta)
        else:hit=False
        previous=u
        hits.append(hit);detail.append(body.step(u,tr.e[50*k:50*k+50]))
    z=np.concatenate(detail);score0=score(tr,z,np.array(hits))
    assert score0.shape==(57,)and np.isfinite(score0).all()
    return score0,np.array(history),np.stack(sent)
def study(r,i,group,task,check=False,options=ACT):
    meta=[];path=[];gap=0.;early=[]
    for h in range(2):
        tr,profile,gain=material(r,i,task,h,group);lines=[]
        for dose in PREP:
            cache=None;rows=[]
            for idx in range(len(options)):
                y,s,u=rollout(tr,profile,gain,r,i,dose,idx)
                if not idx:
                    cache=s,u
                    early.append(u[:4])
                    path.append(s[:9])
                    if check:
                        a,z,c=play(tr,profile,gain,r,i,dose,raw=True)
                        np.testing.assert_array_equal(a["cmd"][:len(u)],u)
                        gap=max(gap,float(abs(score(tr,z,c)-y).max()))
                else:
                    np.testing.assert_array_equal(u[:10],cache[1][:10])
                    np.testing.assert_array_equal(s[:11],cache[0][:11])
                rows.append(y)
            lines.append(rows)
        meta.append(lines)
    for u in early[1:]:np.testing.assert_array_equal(u,early[0])
    assert gap<1.e-9
    return np.asarray(meta),np.asarray(path).reshape(2,3,9,12),gap
def masks(y,ref):
    d=y-ref
    strict=(d[...,:2]<-1.e-7).all(-1)
    task=strict&(d[...,2:6]<=1.e-7).all(-1)
    valid=(y[...,54:56]==0).all(-1)
    rms=(d[...,6:18]<=1.e-7).all(-1);peak=(d[...,18:30]<=1.e-7).all(-1)
    window=(d[...,30:54]<=1.e-7).all(-1)
    full=task&rms&peak&valid
    return dict(strict=strict,task=task,rms=task&rms,peak=task&peak,full=full,window=full&window,
                high=(y[...,6:30]>1.05*ref[...,6:30]+1.e-7).any(-1),rejected=~valid)
