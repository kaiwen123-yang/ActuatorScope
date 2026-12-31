"""Constrained continuous update on issued position commands. Never queries the test mechanism."""
import numpy as np
from zu_core import mapping,active
from wa_fields import length,unit
from wa_solver import action
from zk_forecast import sim,controls,flags
from wt_center import detached,project
from zp_move import feasible,worlds
from zs_basis import matrix
from zk_solve import core
T=matrix()[:,12:]
FAMILY=("physics","joint","direct","conditional","static","recurrent","nocross","wide","winner","no_sensor",
        "joint_equal","joint_posture","joint_path","joint_first","joint_firm","joint_peak","joint_rough","joint_pressure","joint_mix","joint_rms")
def mapswitch(q):return q["maxima"].astype(float)
def rays(geo,x,D,q,kind):
    # Reweight task vs posture per knot using the current configuration and measured cost sensitivities.
    branch=kind.split("_")[0]
    H=D.mean(0)if branch=="physics"else q["G"].astype(float)
    if kind=="joint_pressure":H=np.vstack((H[:4],D.mean(0)[4:]))
    if kind=="joint_mix":H=np.vstack((H[:4],mapswitch(q)[4:]))
    shape=kind.split("_")[-1]if kind in ("joint_equal","joint_posture","joint_path")else "state"
    width=1. if kind=="joint_rough"else 1.6
    L,ratio=mapping(geo,x,np.pad(H,((0,0),(12,0))),kind=shape,width=width)
    R=L[12:,12:]
    prior=D@R;t=H@R
    # Hard cone in each virtual motor. Hard neural task and mean-square rows.
    def rows(a,valid):
        w=np.ones(30)
        if kind=="joint_first":w[[6,12,18,24]]=1.8
        return unit(a[valid])/w[valid,None]
    A=[rows(v,active(v))for v in prior]
    u=unit(prior.mean(0))
    J=None
    if branch!="physics":
        use=active(t,q["prob"])
        if kind!="joint_peak":use[np.r_[4,5,18:30]]=False
        A.append(rows(t,use))
        u=.34*u+.66*unit(t)
        J=q["votes"].astype(float)@R
        # A peak already determined by the prefix has no discretionary gradient.
        J[:,np.r_[4,18:30][q["prob"][:,0]>.91]]=0.
        if kind=="joint_pressure":J[:,4:]=0.
        if kind=="joint_rms":J[:,np.r_[4,5,18:30]]=0.
        if kind=="joint_mix":J[:,4:]=t[None,4:]
        J=unit(J)
    A=np.concatenate(A)
    d=-.8*(.16*u[0]+.84*u[1])
    v,proof=action(A,d,J,(48. if kind=="joint_firm"else 9.)if J is not None else 0.)
    if not v.any()or (A@v).max()>=-1.e-10:
        return np.zeros(48),np.array([0.,float(proof["valid"]),0.,ratio[2:].mean()])
    a=R@v
    amp=abs(T@a).max();a=a/max(amp,1.e-12)
    return a,np.array([1.,float(proof["valid"]),float(-(A@v).max()),ratio[2:].mean()])
def envs(v,x):
    a=[]
    for w in worlds(v):
        b=sim(w,log=True);t=controls(b)
        h=sim(detached(w,t),log=True)
        err=max(abs(b["y"]-h["y"]).max(),abs(t-controls(h)).max())
        assert err<1.e-7
        a.append((w,t,b["y"]))
    assert abs(a[0][1]-x["ref"][:,43:49]).max()<1.e-7
    return a
def candidates(z):
    if not z.any():return [0.]
    return [.00080,.00052,.00034,.00022,.00014,.00009,.00006,.00004,.000025,.000015,.000009,.000005]
def recheck(states,past,z):
    events=[]
    for w,t,y in states:
        u=project(w,t+z)
        assert abs(u-t).max()<=abs(z).max()+1.e-10
        response=sim(detached(w,u))["y"]
        events.append(flags(response,y,past))
    v=np.max(events,0)
    return bool(feasible(v)),v
def backtrack(states,past,a):
    if not a.any():return a,np.zeros(4)
    x=(T@a).reshape(39,6)
    for j,dose in enumerate(candidates(a)):
        z=x*dose
        ok,v=recheck(states,past,z)
        if ok:
            # Production drawdown. Do not assume that a smaller fraction is feasible under switching peaks.
            for t in (.65,1.):
                ok,v=recheck(states,past,z*t)
                if ok:return a*(dose*t),np.array([j+1,dose*t,-v[1],v[2:].max()])
    return a*0.,np.array([len(candidates(a)),0.,0.,0.])
def normalize(states,past,plans):
    dose=min(abs(T@z).max()for z in plans)
    if dose<=1.e-9:return [z*0. for z in plans],0.
    for d in (dose,.65*dose,.36*dose):
        q=[z*(d/abs(T@z).max())for z in plans]
        if all(recheck(states,past,(T@z).reshape(39,6))[0]for z in q):return q,d
    return [z*0. for z in plans],0.
def solve(geo,x,D,maps,v,variants):
    states=envs(v,x);vals=[];audit=[];past=x["past"]
    if "joint_mix"in variants:maps["joint"]["maxima"]=maps["winner"]["G"]
    for k in variants:
        key="joint"if k.startswith("joint_")else k
        a,d=rays(geo,x,D,maps.get(key),k)
        w,g=backtrack(states,past,a)
        vals.append(w);audit.append(np.r_[d,g])
    pair,dose=normalize(states,past,vals[:2])
    vals.extend(pair)
    small=vals[1]*.36
    if small.any()and not recheck(states,past,(T@small).reshape(39,6))[0]:small=vals[1]
    vals.append(small)
    z=np.stack(vals)
    assert np.isfinite(z).all()and abs(z@T.T).max()<.00080001 and not (z@T.T)[:,:30].any()
    return dict(alpha=z,diagnostics=np.stack(audit),aligned=dose)
