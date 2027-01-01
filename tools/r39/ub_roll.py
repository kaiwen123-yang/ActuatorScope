"""Candidate reconstitution and separate virtual and label paths."""
import numpy as np
from vd_world import simulate,cost,world_set,surface,ResponseArm,predicted_contact,environments
from vd_plan import proposal,CAP
from vb_signal import sense,amend
from mx_vbfit import infer
from zk_io import controller,OBS
from mx_vfpaired import actual
from dx_phase import clip_command
def record(a,x,b,old):
    x=np.stack(x);mu,sd,_=infer(x[None],b)
    v=mu[0,-1];u=sd[0,-1]
    z=x[:,53:66];past=np.r_[abs(z[:,0]).max(),abs(x[:,35:41]).max(0),abs(z[:,7:]).max(0)]
    return world_set(a,32,v,u,None,"paired"),past,v
def candidates(geom,W,past,old):
    z=old.copy();best=0.;history=[];origin=None;trial=0
    for it in range(2):
        r=[simulate(w,z,True,True)for w in W]
        if origin is None:origin=np.stack([cost(q,past)[0]for q in r])
        step,_,ok,_=proposal(geom,W[0],z,r,origin,past,True,1. if not it else .47)
        if not ok:break
        dz=W[0]["basis"]@step;move=False
        for f in (1.,.55,.27,.12,.05,.02):
            cand=z+f*dz;trial+=1
            assert abs(cand).max()<CAP+1.e-9 and np.array_equal(cand[:5],old[:5])
            effect=(np.stack([cost(simulate(w,cand),past)[0]for w in W])-origin).max(0)
            code=int(effect[:2].max()>=-1.e-7 or effect[2:6].max()>1.e-7 or effect[30]>1.e-7)+2*int(effect[6:30].max()>1.e-7)
            if code:
                history.append((code,cand));continue
            value=-(.25*effect[0]+.75*effect[1])
            if value>best+1.e-8:
                z=cand;best=value;move=True;history.append((0,cand));break
            history.append((4,cand))
        if not move:break
    keep=[("old",old,0)]
    def add(k,v,c):
        if all(abs(a-v).max()>1.e-10 for _,a,_ in keep):keep.append((k,v,c))
    add("selected",z,0)
    denied=[(c,v)for c,v in history if 1<=c<=3]
    for c,v in denied[:1]+denied[-1:]:add("denied",v,c)
    for c,v in history:
        if c in (0,4):add("other_pass",v,c)
    add("short",old+.36*(z-old),0)
    add("reverse",np.clip(old-.36*(z-old),-CAP,CAP),0)
    return z,keep,[trial,len(denied),sum(c==0 for c,v in history)]
def observer(s,m,w,packets,wire):
    a=controller(s,m,w,geometry=False)
    for k,y in enumerate(packets):
        if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
        a.ctrl.pi.committed=wire[k].copy()
        u=a.step(k,y)[0];assert np.array_equal(u,wire[k])
    return a
def act(a,z,sensor,step):
    amend(a,a.ctrl.pi.last,z[0]);u=[];trace=[]
    for t in range(len(z)):
        y=sensor(t);cmd=a.step(t+33,y)[0]
        if t+1<len(z):amend(a,cmd,z[t+1])
        u.append(cmd);trace.append(step(t,cmd))
    return np.stack(u),np.vstack(trace)
def virtual(a,v,z):
    par=a.ctrl.pi;r=a.ref
    obj=ResponseArm(r["q"],a.coef,a.j,True)
    obj.restore(a.obs.filter.obs.device.o.state());obj.fn=predicted_contact();obj.sub=2
    gain=np.clip(1.+v[:6],.55,1.55)
    obj.x[:30]+=v[11:41];obj.x[32:44]+=v[41:53]
    obj.args[0][30:36]*=gain
    mat=surface(a,dict(nominal=r["nominal"]),v);e=environments(mat[:4],50)
    obj.step(par.last,e)
    return act(a,z,lambda t:obj.x[OBS].copy(),lambda t,u:obj.step(u,e))
def compressed(v,goal,past):
    # 31 remaining periods. Clock and force residuals agree with the label evaluator.
    w=np.vstack((np.zeros((1650,v.shape[1])),v));x=actual(w,goal)
    ix=np.r_[4,18:30];x[ix]=np.maximum(x[ix],past)
    return x
def rms(x):return np.sqrt(np.mean(x*x))
