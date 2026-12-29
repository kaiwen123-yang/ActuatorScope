"""Finite proposed control changes. The actual future noise sequence is not available to design."""
from dx_pressfast import *
from mx_dxtouchctl import get_models
from dx_project import active_fn
PPLAN=PF_FILES+("dx_contactplan.py",)
STEPS_P=(.00070,.00028,.000105,.00004,.000014,.000005)
def command_scenarios():
    # Distinguish sensor uncertainty from actuator mismatch with common antithetic samples.
    a=np.random.default_rng(4017400).normal(size=(2,REMAIN,12))*NOISE
    return (None,a[0],-a[0],a[1],-a[1])

def inputs_case(d,co,z,j,mat):
    m=d["estimate"]
    original=m.state()
    o,s,_=candidate_world(d,mat);o.restore(s)
    x=snapshot(o);o.restore(original)
    par=model_vector(d["geo"],z,j,True)
    return d,co,par,x,np.r_[mat,0.,0.,0.]

def make_pressure(args,noise0=None,sub=2,refresh=3):
    nominal=press_forward(*args,sub=sub,refresh=refresh,tangent=True,noises=noise0)
    return dict(**nominal,args=args,noise=noise0,sub=sub,refresh=refresh)

def pressure_constraints(w,col,trust=.00012,safety=0.):
    # First 4: force RMS across remaining task and slide, lateral RMS in the same two windows.
    D=w["g"]*col
    norm=np.linalg.norm(D,axis=1)
    keep=norm>1.e-7;keep[:4]=True
    base=D/np.maximum(1.e-12,norm[:,None])
    A=base[keep]
    b=np.zeros(len(A))
    # Separate the maximum of every 10ms segment from the overall peak.
    peak=w["peak"]
    ref=w["y"][np.r_[4,18:30]]
    gap=ref-peak[:,:,0]
    assert np.min(gap)>-1.e-8
    a=peak[:,:,1:]*col
    norm=np.linalg.norm(a,axis=2)
    margin=np.r_[.007,np.repeat([.001,.0005],6)]*safety
    slack=np.maximum(0.,gap-margin)
    live=(norm>1.e-6)&(slack<2.*trust*norm)&(gap>1.e-10)
    if live.any():
        extra=a[live]/norm[live,None]
        A=np.vstack([A,extra])
        b=np.r_[b,slack[live]/(norm[live]*trust)]
    return A,b,base[:2]

def press_direction(worlds,weighted=True,prefer=.6,safety=0.,trust=.00012):
    if weighted:
        amplitude=worlds[0]["y"][12:18]
        col=np.tile(np.clip(amplitude/plant.KP/.025,.012,1.),8)
    else:col=np.ones(48)
    entries=[pressure_constraints(w,col,trust,safety)for w in worlds]
    A=np.ascontiguousarray(np.vstack([e[0]for e in entries]))
    b=np.concatenate([e[1]for e in entries])
    g=np.mean([e[2].mean(0)for e in entries],0)
    assert A.shape==(len(b),48) and g.shape==(48,)and b.min()>=0.
    x=np.zeros(48);meta=np.zeros(4)
    code=active_fn()(len(b),A.ctypes.data,b.ctypes.data,g.ctypes.data,.18,prefer,95,x.ctypes.data,meta.ctypes.data)
    if code:return QBASE.copy(),0.,len(A)
    margin=float(np.min(b-A@x))
    assert np.max(abs(x))<=1.+1e-8
    if margin<=1.e-8 or not np.isfinite(margin):return QBASE.copy(),0.,len(A)
    return CURVES@(x*col).reshape(8,6),margin,len(A)

def approve_pressure(direction,worlds,steps=STEPS_P):
    count=0
    if np.any(direction):
        for scale in steps:
            a=direction*scale
            estimates=[]
            for w in worlds:
                y=press_forward(*w["args"],a=a,sub=w["sub"],refresh=w["refresh"],noises=w["noise"])["y"]
                count+=1
                if not qualifies(y,w["y"]):break
                estimates.append((w["y"][:2]-y[:2]).min())
            else:return a,min(estimates),count
    return QBASE.copy(),0.,count

def solve_policy(worlds,**kwargs):
    d,m,n=press_direction(worlds,**kwargs)
    a,g,c=approve_pressure(d,worlds)
    return dict(action=a,margin=m,gain=g,calls=c,rows=n)

def get_contact_models():
    return get_models(verify(DIR/"dxtouchctl/weights"))

def predicted_set(pkt,z,j,co,models):
    surf=fit_material(pkt,models)
    plans={k:inputs_case(pkt,co,z,j,t["model"])for k,t in surf.items()}
    return surf,plans

def true_motion(tr,pkt,s,h,actions):
    unique,idx=np.unique(actions,axis=0,return_inverse=True)
    actual0=np.stack([lower(tr,pkt,s,h,unique,sub)for sub in (2,4)])
    return actual0[:,idx]

def prepare_options(pkt,z,j,models,co):
    surf,plans=predicted_set(pkt,z,j,co,models)
    source={k:make_pressure(plans[k])for k in READOUTS}
    strong=source["observer_pair"]
    draws=command_scenarios()
    group=[strong]+[make_pressure(plans["observer_pair"],u)for u in draws[1:]]
    estimates={k:solve_policy([w])for k,w in source.items()}
    third=[source[n]for n in ("observer_pair","impulse","ridge")]
    estimates["unscaled"]=solve_policy([strong],weighted=False)
    estimates["guard"]=solve_policy([strong],safety=1.)
    estimates["voters"]=solve_policy(third)
    estimates["resample2"]=solve_policy(group[:3])
    estimates["resample4"]=solve_policy(group)
    estimates["all"]=solve_policy(third+group[1:])
    return estimates
