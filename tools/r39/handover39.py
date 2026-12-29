"""B17 post-hoc synthetic load handover, using the existing R36 PiPER-H plant.

Vertical force rig, not a simulated free object or real commands. Two load
suffixes have the exact same initial state, actuator parameters and history.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from arm_stopping39 import table

top=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(top),str(top/"tools"),str(top/"tools/r36")]
import sixplant as plant

COUNT=24
START=2400
STEPS=3800
PERIOD=50
METHODS=("feedback","label","freeze","update","privileged")
SENSORS=("normal","nominal")
Z=np.array([0.,0.,1.])
K0=900.
RANGE=.12
SLEW=.025


def ramp(t,a,b):
    v=np.clip((t-a)/(b-a),0.,1.)
    return v*v*(3.-2.*v)


def scenario(i):
    q,_,delta=plant.sample(390018,i)
    # 24 different poses and hidden servo constants from the existing generator.
    weight=(.2+.2*(i%3))*9.81
    stiffness=(600.,900.,1200.)[(i//3+i%2)%3]
    return q,delta,weight,stiffness


def force_instant(depth,speed,k):
    return max(0.,k*depth-5.*speed) if depth>0 else 0.


class Controller:
    def __init__(self,q0,label,kind,mode,rate=.14):
        self.model=plant.robot(0.)
        self.data=plant.mj.MjData(self.model)
        _,self.g0,_,self.J0,self.p0=plant.terms(self.model,self.data,q0,np.zeros(6))
        self.q0=q0.copy()
        self.method=kind
        self.rate=rate
        self.mode=mode
        self.label=label if kind=="label" else None
        self.last=q0.copy()
        self.i=0.
        self.est=0.
        self.inv=self.J0.T@np.linalg.inv(self.J0@self.J0.T+.02**2*np.eye(3))

    def step(self,tick,q,amps,measured,target,privilege=None):
        # Nominal static inverse, no true contact parameters or hidden gains.
        _,gravity,_,J,tip=plant.terms(self.model,self.data,q,np.zeros(6))
        f=measured if self.mode=="normal" else K0*max(self.p0[2]-tip[2],0.)
        assert (self.mode=="normal") == (measured is not None)
        j=J[2]
        # Kt*i is only an approximate transmitted torque during motion.
        raw=f+j@(plant.KT*amps-gravity)/(j@j+1.e-6)
        if self.method=="update" or (self.method=="freeze" and tick<START):
            self.est=.72*self.est+.28*np.clip(raw,0.,8.)
        elif self.method=="label":
            self.est=self.label
        elif self.method=="privileged":
            self.est=privilege
        assert (self.method=="privileged")== (privilege is not None)
        self.i=np.clip(self.i+self.rate*(f-target),-6.,6.)
        desired=self.q0-self.inv[:,2]*(target/K0)
        _,bias,_,planJ,_=plant.terms(self.model,self.data,desired,np.zeros(6))
        extra=bias-self.g0+planJ[2]*(self.est-target+self.i)
        request=desired+(1./plant.KP+1./plant.K)*extra
        result=np.clip(request,np.maximum(self.last-SLEW,self.q0-RANGE),
                       np.minimum(self.last+SLEW,self.q0+RANGE))
        self.last=result
        return result.copy(),self.est,f,bool(np.max(abs(result-request))>1e-10)


def signals(i,released):
    q,delta,W,k=scenario(i)
    time=np.arange(STEPS)
    target=2*ramp(time,0,600)
    weight=W*ramp(time,900,1350)
    if released:
        weight*=1-ramp(time,START,2800)
    return q,delta,W,k,target,weight


def simulate(i,released,mode,kind,sub=2,rate=.14):
    q,delta,W,k,fd,load=signals(i,released)
    obj=plant.Plant(0.,q,delta)
    ctrl=Controller(q,W,kind,mode,rate)
    now=obj.initial.copy()
    data=plant.mj.MjData(obj.model)
    origin=obj.tip0.copy()
    cmd=np.empty((STEPS+1,6));cmd[0]=q
    hist=np.empty((STEPS,6))
    currents=np.empty((STEPS,6))
    torque=np.empty((STEPS,6))
    output=np.empty((STEPS,6))
    tcp=np.empty((STEPS,3))
    clips=0
    sat=np.empty(STEPS,dtype=bool)
    h=.001/sub

    def contact(z):
        data.qpos[:]=z[2]
        data.qvel[:]=z[3]
        plant.mj.mj_kinematics(obj.model,data)
        plant.mj.mj_comPos(obj.model,data)
        tip=data.body("link6")
        p=tip.xpos+tip.xmat.reshape(3,3)@plant.POINT
        jac=np.empty((3,6))
        plant.mj.mj_jac(obj.model,data,jac,None,p,obj.model.body("link6").id)
        return force_instant(origin[2]-p[2],jac[2]@z[3],k)

    offset=np.arange(6)
    for t in range(STEPS):
        f=contact(now)
        if t%PERIOD==0:
            action,est,seen,limit=ctrl.step(t,now[2],now[4],
                    f if mode=="normal" else None,fd[t],load[t] if kind=="privileged" else None)
            clips+=int(limit)
        cmd[t+1]=action
        delayed=cmd[np.maximum(t+1-plant.DELAY_MS,0),offset]
        for b in range(sub):
            a=f if b==0 else contact(now)
            dx,tau,raw,p=obj.rhs(now,delayed,Z*(a-load[t]))
            if not b:
                tcp[t]=p-origin
                hist[t]=[f,fd[t],load[t],est,seen,p[2]-origin[2]]
                currents[t]=now[4]
                output[t]=now[2]
                torque[t]=tau
                sat[t]=(abs(raw)>plant.CAP).any()
            mid=now+.5*h*dx
            vel,_,_,_=obj.rhs(mid,delayed,Z*(contact(mid)-load[t]))
            now+=h*vel
    assert np.isfinite(now).all() and np.isfinite(hist).all() and np.isfinite(output).all()
    assert abs(cmd-q).max()<=RANGE+1e-8 and abs(np.diff(cmd,axis=0)).max()<=SLEW+1e-8
    return hist,cmd[1:],tcp,currents,torque,output,sat,clips


def measures(result,begin,end):
    h,u,p,amps,tau,q,sat,clips=result
    s=slice(begin,end)
    rms=lambda x:np.sqrt(np.mean(x*x))
    f,fd,w,m,obs,z=h[s].T
    out=dict(force_rms_N=rms(f-fd),force_peak_N=f.max(),peak_abs_N=max(abs(f-fd)),
             lateral_rms_mm=1000*rms(np.linalg.norm(p[s,:2],axis=1)),
             deflection_mm=1000*max(abs(z)),unloaded_ms=np.sum(f<1e-6),
             load_err_N=rms(m-w),observed_err_N=rms(f-obs),
             saturated_ms=sat[s].sum(),whole_run_clips=clips)
    for key,v in (("current_A",amps),("shaft_Nm",tau)):
        for j in range(6):
            out[f"{key}{j+1}_rms"]=rms(v[s,j])
            out[f"{key}{j+1}_peak"]=np.max(abs(v[s,j]))
    return out


def run_group(i):
    rows=[]
    check=[]
    first={}
    for released in (False,True):
        for mode in SENSORS:
            prev=None
            for kind in METHODS:
                r=simulate(i,released,mode,kind)
                key=(mode,kind)
                if not released:
                    first[key]=r
                else:
                    for x,y in zip(first[key][:7],r[:7]):
                        np.testing.assert_array_equal(x[:START],y[:START])
                if kind=="freeze":
                    prev=r
                if kind=="update":
                    for x,y in zip(prev[:7],r[:7]):
                        np.testing.assert_array_equal(x[:START],y[:START])
                for part,a,b in (("all",0,STEPS),("taken",1600,START),("after",START,STEPS)):
                    rows.append(dict(parent=i,suffix="handover" if released else "carry",
                         mode=mode,method=kind,period=part,
                         force_N=scenario(i)[2],pad_N_m=scenario(i)[3],**measures(r,a,b)))
                if i<2 and released and kind in ("freeze","update"):
                    finer=simulate(i,released,mode,kind,4)
                    m1,m2=(measures(x,START,STEPS) for x in (r,finer))
                    check.append(dict(parent=i,mode=mode,method=kind,
                        delta_force_N=abs(m1["force_rms_N"]-m2["force_rms_N"]),
                        delta_xy_mm=abs(m1["lateral_rms_mm"]-m2["lateral_rms_mm"])))
    return rows,check


def main(out,workers):
    with ProcessPoolExecutor(workers) as pool:
        logs=[]
        checks=[]
        for j,(rows,test) in enumerate(pool.map(run_group,range(COUNT))):
            logs+=rows;checks+=test
            print(j+1,len(logs),flush=True)
    assert len(logs)==COUNT*60 and len(checks)==8
    table(out,"handover_runs.csv",logs)
    table(out,"handover_integration.csv",checks)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    assert __debug__ and 1<=args.workers<=16
    main(args.output,args.workers)
