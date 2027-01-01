"""Live packets, with no access to the external simulator or the task seed."""
import numpy as np
from dx_phase import clip_command
def geometry(g,q):
    J=g.terms(q)[3];T=np.linalg.pinv(J)@J
    return J,np.eye(6)-T
def lever(g,q):
    j,n=geometry(g,q);w=j[2];h=1.e-5
    # Reduce the maximum load moment using a smooth eighth power.
    def loss(v):
        b=g.terms(v)[3][2]
        return np.linalg.norm(b,8)
    a=np.array([(loss(q+h*d)-loss(q-h*d))/(2*h)for d in np.eye(6)])
    ray=-(n@a)
    if abs(ray).max()<1.e-10:return np.zeros(6)
    ray/=abs(ray).max()
    assert abs(j@ray).max()<1.e-8
    return ray
def prepose(g,q,sign=1.):
    x=np.zeros((64,6));r=lever(g,q)*sign
    for k in range(6,25):
        x[k]=.00048*np.sin(np.pi*(k-5)/20.)**2*r
    return x
def amend(a,u,delta):
    ctrl=a.ctrl.pi
    q,sat=clip_command(ctrl.committed+delta,u,a.ref["q"])
    ctrl.committed=q
    return sat
def sense(a,k,y,u):
    r=a.ref;J,p=a.geom.terms(y[:6])[3:5];z=a.sensor.estimate[-1]
    target=r["request"][k*50];v=J[2]@z[1:7]
    return np.r_[k/64.,target[3],1000*(p-target[:3]),1000*(r["nominal"]-p[2]),v,
       a.ctrl.pi.integral,a.ctrl.adjust,r["m0"],a.coef[:7],r["start"],J[2],
       y[:6]-r["start"],y[6:],u-y[:6],r["qr"][k]-y[:6],z,a.sensor.memory[-1]].astype("f")
