"""Null-space posture planning and bounded operational feedback for a simulated tether.

The fixture reference and the comparison criteria do not change. Height compensation and
feedback gains are allowed to vary. Planned orientation remains unconstrained.
"""
import warnings
from scipy.optimize import minimize
from dx_direction import *
POST_FILES=DFILES_T+("mx_dxdirection.py","dx_posture.py")
DISP=0.0025

def station(d,k,adjust):
    # Constrain the offset. Assumed pulling force follows k*(travel - point displacement).
    target=d["demand"]
    off=target*(1./700.-1./k)
    if not adjust:return target,0.
    bounded=np.clip(off,-DISP,DISP)
    fitted=k*(target/700.-bounded)
    return float(max(.92*target,fitted)),float(bounded)

def envelope_cost(h,q,force):
    b,j,p=h.terms(q)
    req=b-j*force
    cmd=h.start+q-h.q+h.compliance*(req-h.g0)
    return req/plant.CAP,(cmd-h.geo.q0)/.32,p

def find_pose(h,force,target,scale=.30,torque_only=False):
    q=h.q
    delta=h.axis*target
    g=h.geo
    begin=g.ik(h.center+delta,q)
    lo,hi=g.model.jnt_range.T
    low=np.maximum(g.q0-scale,lo+.04)
    high=np.minimum(g.q0+scale,hi-.04)
    def values(v):
        load,cmd,point=envelope_cost(h,v[:6],force)
        upper=np.array([v[6]])
        # The extra epigraph coordinate covers command authority beyond a preferred 0.96 radius.
        a=np.r_[upper-load,upper+load,1.-np.sum(((v[:6]-begin)/(scale*1.25))**2)]
        if not torque_only:a=np.r_[a,.96+v[7]-cmd,.96+v[7]+cmd]
        return np.r_[100.*(point-h.center-delta),a]
    def cost(v):return v[6]+.07*np.sum((v[:6]-begin)**2)+1.1*v[7]
    warm=np.r_[begin,2.,1.]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        res=minimize(cost,warm,bounds=list(zip(low,high))+[(0.,8.),(0.,8.)],method="SLSQP",
                 constraints=[dict(type="eq",fun=lambda v:values(v)[:3]),dict(type="ineq",fun=lambda v:values(v)[3:])],
                 options={"ftol":1.e-7,"maxiter":65})
    ok=bool(res.success and abs(values(res.x)[:3]).max()<2.e-5 and values(res.x)[3:].min()>-1.e-6)
    return (res.x[:6].copy()if ok else begin),ok

def path_for(h,q1,offset):
    t=np.arange(EARLIEST,END,50)
    w=ramp(t,EARLIEST-25,1000.)-ramp(t,3750,600.)
    k=h.reference[t]/h.reference.max()
    g=h.geo
    q=[];points=[]
    for u,beta in zip(w,k):
        center=h.center+offset*beta*u*h.axis
        pose=g.ik(center,h.q+u*(q1-h.q))
        q.append(pose);points.append(center)
    q=np.array(q);targets=np.array(points)
    terms=[h.terms(x)for x in q]
    lo,hi=g.model.jnt_range.T
    error=np.linalg.norm(np.stack([x[-1]for x in terms])-targets,axis=1)
    if not ((q>=lo+.02)&(q<=hi-.02)).all()or error.max()>4.e-6:return None
    return q,terms,targets

def options(d):
    h=d["policy"];k=estimate_stiffness(d)
    poses=family_poses(h);j=equilibrium(h,poses).argmin()
    choices={"fixed":(poses[0],0.,d["demand"]),"geometry":(poses[j],0.,d["demand"])}
    ok=[]
    for kind,scale,adjust,torque in (("free",.30,False,True),("authority",.30,False,False),
                                      ("project",.30,True,False),("far",.42,True,False)):
        f,off=station(d,k,adjust)
        q1,fit=find_pose(h,f,off,scale,torque)
        if path_for(h,q1,off)is None:
            q1=poses[0];off=0.;f=d["demand"];fit=False
        choices[kind]=q1,off,f
        ok.append(fit)
    a,b=station(d,k,True)
    choices["center"]=h.q.copy(),b,a
    if path_for(h,h.q,b)is None:choices["center"]=choices["fixed"]
    return choices,np.asarray(ok)

def act(h,y,t,q,aux,target,alpha,lateral,along,ki,prop):
    # Position feedback is split into components along and across the imposed force.
    f,p=sensor(h.geo,h.pair,h.mass,y,h.axis)
    if h.prior>4. and f<.24*h.prior and h.reference[t]>.5*h.prior:h.stop=True
    h.prior=max(0.,f)
    fd=0. if h.stop else h.reference[t]*(1.+(alpha-1.)*ramp(t,EARLIEST-25,1000.))
    err=fd-np.clip(f,-2.,65.)
    h.acc=0. if h.stop else float(np.clip(h.acc+ki*err,-3.,3.))
    pressure=0. if h.stop else max(0.,fd+prop*err+h.acc)
    b,j,_=aux
    u=h.start+(q-h.q)+h.compliance*(b-h.g0-j*pressure)
    r=target-p;normal=h.axis*(r@h.axis)
    J=h.geo.terms(y[:6])[3]
    command=u+h.geo.invJ(J)@(lateral*(r-normal)+along*normal)
    h.last,clip=clip_command(command,h.last,h.geo.q0,radius=.32,slew=.036)
    return h.last.copy(),[f,clip,h.stop]

def render(d,t,pose,policy=(.58,.13,.23,0.),density=2,fastpath=None):
    h=d["policy"]
    q1,off,scaled=pose
    path,terms,p0=path_for(h,q1,off)if fastpath is None else fastpath
    outputs=[]
    obj=t["actual"];obj.sub=density
    for event in SHOCK_NAMES:
        h.restore(t["policy"]);obj.restore(t["initial"])
        e=t["env"].copy()
        if event=="drop":e[BREAK:,3:5]=0.
        pieces=[];values=[]
        for k,stamp in enumerate(range(EARLIEST,END,50)):
            y=obj.x[OBS].copy()
            if t["noise"]is not None:y+=t["noise"][stamp//50]
            u,info=act(h,y,stamp,path[k],terms[k],p0[k],scaled/d["demand"],*policy)
            pieces.append(obj.step(u,e[stamp:stamp+50]));values.append(info)
        v=np.vstack(pieces)
        if event=="normal":prefix=v[:BREAK-EARLIEST]
        else:np.testing.assert_array_equal(prefix,v[:BREAK-EARLIEST])
        outputs.append(pull_metrics(d,v,np.stack(values)))
    return pair_data([outputs])

def baseline(d,t,density):
    # Preserve the original clipping of the measured force at 28 N for an exact baseline.
    return enact(d,t,np.array([d["policy"].q]),density)
