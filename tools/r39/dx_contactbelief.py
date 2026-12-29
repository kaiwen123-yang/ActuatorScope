"""Infer local surface behavior from actual causal q, i and a force observation model.
Only the evaluator opens the material profile. The controller may query a family of hypotheses.
"""
from dx_curvature import *
from dx_ratemetrics import coupled_source
from dx_dynamic import compiled

SFITFILES=QUADFILES+("dx_contactbelief.py","mx_dxtouchctl.py",DIR/"dxtouchctl/weights/done.json")
READOUTS=("nominal","static","impulse","ridge","raw_pair","observer_pair")
GRID_K=np.array([350.,450.,550.,650.,775.,900.,1050.,1200.,1400.,1600.,1850.,2200.])
DELTA_H=np.linspace(-.0021,.0021,29)
GRID_C=(4.,10.,16.)
BETA_C=(0.,.24,.64)

@lru_cache(None)
def predicted_contact():
    # Same mass and actuator hypothesis as the hard library. No actual surface coordinates.
    s=coupled_source(True)
    key="F=depth>0?positive(e[3]*depth-e[4]*v[2]):0;"
    assert s.count(key)==1
    s=s.replace(key,"F=depth>0?positive(e[3]*depth*(1.+e[5]*depth/.003)-e[4]*v[2]):0;")
    return compiled(s,True)

@lru_cache(None)
def grid():
    h,k,c,b=np.meshgrid(DELTA_H,GRID_K,GRID_C,BETA_C,indexing="ij")
    candidates=np.column_stack([v.flatten()for v in (h,k,c,b)])
    # Weak, separate priors. Linear surface has half the mass at a given k, c and depth.
    penalty=.25*(np.log(candidates[:,1]/900.)/.6)**2+np.where(candidates[:,3]>0.,np.log(2.),0.)
    return candidates,penalty

def envelope_fit(plane,height,vz,f,law,use=14):
    # Unknown contact point and constitutive slope are competing explanations.
    if law=="nominal":
        return dict(model=np.array([plane,900.,10.,0.]),spread=np.zeros(4),mode=np.zeros(4),active=0)
    z=height[-use:];w=vz[-use:];force=f[-use:].clip(0.,6.)
    cand,penalty=grid()
    depth=plane+cand[:,0:1]-z[None]
    predicted=np.where(depth>0.,np.maximum(0.,cand[:,1:2]*depth*(1.+cand[:,3:]*depth/.003)-cand[:,2:3]*w),0.)
    # A bounded loss and a recency weighting limit contradictory older force assignments.
    sigma=.125
    residual=(predicted-force)/sigma
    weight=.93**np.arange(len(z)-1,-1,-1)
    objective=((np.sqrt(1.+residual**2)-1.)*weight).sum(1)+penalty
    u=np.exp(-(objective-objective.min()));u/=u.sum()
    a=np.array([plane,0.,0.,0.])
    mode=cand[objective.argmin()]+a
    mean=u@cand
    var=u@((cand-mean)**2)
    return dict(model=mean+a,spread=np.sqrt(var),mode=mode,active=int((force>.15).sum()))

def material_series(pkt,models):
    # Packet r[k] contains only pre-command information. Reuse identical measurements in each readout.
    nets={k:(RidgeTick(models[k])if k=="ridge"else DirectNet(k,models[k]))for k in READOUTS[3:]}
    p=[];f=[];velocity=[]
    for k,(r,y)in enumerate(zip(pkt["readings"],pkt["obs"])):
        comp=r["mechanics"]
        state=[m.forward(r["x"],r["base"],comp[:6],y)[0]for m in nets.values()]
        _,_,_,J,q=pkt["geo"].terms(y[:6])
        f.append(np.r_[r["base"][14],comp[3],comp[0],[s[0]for s in state]])
        velocity.append(np.r_[np.full(3,J[2]@r["base"][2:8]),[J[2]@s[2:8]for s in state]])
        p.append(q[2])
    return np.stack(p),np.stack(velocity),np.stack(f)

def environments(model,n):
    h,k,c,b=model
    env=env_for(1,n,h,k,c)
    env[:,5]=b
    return env

def candidate_world(d,estimated):
    # The supplied state was propagated under applied commands, then corrected through 950 ms.
    o=d["estimate"];o.fn=predicted_contact()
    observed=o.state()
    v=environments(estimated,50*REMAIN+50)
    o.step(d["tape"][-1],v[:50])
    s=o.state()
    o.restore(observed)
    return o,s,v[50:]

def fit_material(pkt,models):
    z,w,f=material_series(pkt,models)
    return {k:envelope_fit(pkt["ref"]["nominal"],z,w[:,i],f[:,i],k)for i,k in enumerate(READOUTS)}

def full_prefix(seed,i,family,material,models,shared=None):
    tr=trial(seed,i,family,material,shared=shared)
    z,j=calibrate(tr)
    pkt,state,early=prefix_hold(tr,z,j)
    w=fit_material(pkt,models)
    return tr,z,j,pkt,state,early,w

def check_consequences(pkt,estimates):
    curves=[];errors=[];saved=pkt["estimate"].state()
    for k in READOUTS:
        q=estimates[k]["model"]
        o,s,env=candidate_world(pkt,q)
        val=[]
        for a in (0.,.4,-.4):
            v=np.zeros_like(QBASE)
            v[:4]=a*pkt["ref"]["axis"][EDIT:EDIT+4]
            y,_=continue_pressure(pkt,o,s,env,v)
            val.append(y[:200,50].mean())
            if not a:curves.append(y[::50,50])
        errors.append(val)
        # Restore the measured state at the common cut, including the queue and fractional delay register.
        o.restore(saved)
    return np.array(curves),np.array(errors)

def observed_output(tr,pkt,state):
    y=[];trace=None
    for a in (0.,.4,-.4):
        v=np.zeros_like(QBASE)
        v[:4]=a*pkt["ref"]["axis"][EDIT:EDIT+4]
        t,_=continue_pressure(pkt,tr["sim"],state,tr["real"][1000:MSEC],v,tr["noise"][EDIT:LC])
        if not a:trace=t[::50,50]
        y.append(t[:200,50].mean())
    return trace,np.array(y)
