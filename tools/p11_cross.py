"""Cross-check P11D against a batched JAX scan and export a small MATLAB fixture."""
from pathlib import Path
import argparse
import os
import numpy as np

import jax
import jax.numpy as j
from scipy.io import savemat

from p11_family import WORK, load, start, simulate, P0
from p11_tasks import table

jax.config.update("jax_enable_x64",True)


def equation(s,p,cmd,k,g):
    a,v,q,w,i,z,pos,vel,heat,fr,low = s[:11]
    raw_input = s[10+p[7].astype(j.int32)]
    clip = lambda x,b:j.clip(x,-b,b)
    hold = j.where((k%17==0)&(g!=0),clip(cmd+g*(cmd-s[15]),.34),s[16])
    sent = j.where(g==0,cmd,hold)
    low = low+p[10]*(raw_input-low)
    vel = vel+clip(clip(1000*(low-pos),p[11])-vel,.001*p[12])
    pos = pos+vel*.001
    e = pos-a
    cascade = clip(p[0]*e/p[1],7.)-v
    request = j.where(p[8]==2,p[1]*cascade,p[0]*e-p[1]*v)+j.where(p[8]!=0,z,0.)
    lim = p[3]*j.maximum(.6,1.-p[14]*heat)
    tau = clip(request,lim)
    dz = j.where(p[8]==2,p[2]*.031*cascade,p[2]*e)
    dz = j.where(p[9]==0,dz+18*(tau-request),dz)
    dz = j.where((p[9]==1)&(dz*(request-tau)>0),0.,dz)
    zi = z+dz*.001
    z = j.where(p[8]==0,z,j.where(p[9]==2,clip(zi,.25*lim),zi))
    last = a
    dt = .00025
    for _ in range(4):
        i = i+(1-j.exp(-2*j.pi*p[5]*dt))*(tau/.5994-i)
        gap = j.where(p[6]==0,1.,j.tanh((a-q)/j.maximum(p[6],1.e-15)))
        load = 160*(a-q-p[6]*gap)+.28*gap**2*(v-w)
        cap = p[15]*(.08+.045*j.exp(-v*v/.0144))*(1.+p[13]*j.where(v>=0,1.,-1.))
        fr = (fr+dt*14*v)/(1+dt*14*j.abs(v)/cap)
        v = v+dt*(.5994*i-load-fr-.012*v)/.0008766
        w = w+dt*load/p[4]
        a,q = a+dt*v,q+dt*w
        heat = heat+dt*(.2975*i*i-.45*heat)/12
    return j.stack([a,v,q,w,i,z,pos,vel,heat,fr,low,sent,*s[11:14],last,hold,s[15],s[17]])


def whole(s,p,u,g):
    def step(s,x):
        i,r = x
        nxt = equation(s,p,r,i,g)
        return nxt,nxt[2]
    return jax.lax.scan(step,s,(j.arange(len(u)),u))


def audit(d):
    h, par, plan, g = d["rx"][:,:,0], d["params"],d["plan"],d["gain"]
    batch = jax.jit(jax.vmap(whole))
    x0 = start(h)
    cut = batch(x0,par,h,np.zeros(len(h)))[0]
    _,pred = batch(j.repeat(cut,7,axis=0),j.repeat(j.asarray(par),7,axis=0),
                   plan.reshape(-1,200),g.ravel())
    y = np.asarray(pred).reshape(plan.shape)
    np.testing.assert_allclose(cut,d["cut"],atol=2e-9,rtol=1e-9)
    np.testing.assert_allclose(y,d["labels"],atol=2e-9,rtol=1e-9)
    rows = []
    for task in range(1,5):
        mask = d["parent"]%4==task-1
        truth = d["labels"][mask]
        ref = d["ref"][mask,None]
        picked = lambda a: ((a-ref)**2).mean(-1).argmin(-1)
        rows.append(dict(task=task,parents=int(mask.sum()//8),histories=int(mask.sum()),
                         trajectories=int(mask.sum()*7),max_state_abs=abs(np.asarray(cut)[mask]-d["cut"][mask]).max(),
                         max_q_rad=abs(y[mask]-truth).max(),rms_q_rad=np.sqrt(((y[mask]-truth)**2).mean()),
                         changed=int((picked(y[mask])!=picked(truth)).sum())))
    table("cross_jax",rows)
    print(rows)
    # Independent one-sided and AD tests, including a deliberately exact kink.
    # Construct a known servo state. The threshold is selected from the issued
    # command, so the dynamics are continuous in the torque bound at this step.
    s = j.zeros(19).at[11].set(.125)
    def q(limit):
        return 1000*equation(s,j.asarray(P0).at[3].set(limit),.0,0,.0)[2]
    rows = []
    for lim in (2.8,3.5,4.2):
        eps = 1e-5
        left = float((q(lim)-q(lim-eps))/eps)
        right = float((q(lim+eps)-q(lim))/eps)
        ad = float(jax.grad(q)(lim))
        if lim!=3.5:
            np.testing.assert_allclose([left,right],ad,rtol=.001,atol=1.e-6)
        else:
            assert left>0 and right==0
        rows.append(dict(limit_Nm=lim,left_mrad_per_Nm=left,right_mrad_per_Nm=right,
                         AD_mrad_per_Nm=ad,kink=lim==3.5))
    print(rows)
    table("cross_slope",rows)


def main():
    d = load("pilot", True)
    assert len(d["parent"])==256
    print("JAX",jax.__version__,jax.devices())
    audit(d)
    # Four parent fixture for an independent vectorized MATLAB implementation.
    keys = ("params","plan","gain","cut","labels","ref")
    savemat(WORK/"cross.mat",dict(u=d["rx"][:32,:,0],**{k:d[k][:32] for k in keys}))


if __name__=="__main__":
    main()
