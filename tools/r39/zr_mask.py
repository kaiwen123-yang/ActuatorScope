"""Use only 20 actual packets for the high-level plan, rolling a local arm forward in place of packets 20..24.
The physical feedback law continues receiving the real packets on execution."""
from zk_io import (controller,init_world,ResponseArm,predicted_contact,OBS,probe,envelope_fit,
                   environments,state,load_control,weigh,sw_sample)
import numpy as np
def prefix(s,m,w,r,i,tap):
    a=controller(s,m,w);env=init_world(s,r,i,2)
    obs=[];cmd=[]
    try:
        for k in range(20):
            y=env.sensed(k);obs.append(y.copy())
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k==19:probe(a,tap)
            u=a.step(k,y)[0];cmd.append(u.copy())
            if k<19:env.advance(k,u)
    finally:env.reset_parameters()
    return a,obs,cmd
def blind(a,obs,cmd):
    assert len(obs)==len(cmd)==20 and a.ctrl.pi.step==20
    d=state(a,obs,cmd);mat=d["mat"]
    copy=ResponseArm(a.ref["q"],a.coef,a.j,True)
    copy.restore(a.obs.filter.obs.device.o.state())
    copy.fn=predicted_contact();copy.sub=2
    for k in range(20,25):
        copy.step(cmd[-1],environments(mat,50))
        pseudo=copy.x[OBS].copy()
        u=a.step(k,pseudo)[0];cmd.append(u.copy());obs.append(pseudo)
    assert np.isfinite(obs).all()
    return a,state(a,obs,cmd)
def before(d):
    pos=d["per"][:19].reshape(19,-1)
    x=np.column_stack([pos,d["obs"][:19],d["memory"][:19]])
    return x,d["diag"][:7].copy()
