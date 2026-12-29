"""Single-axis known-pair opportunity test. It does not train or validate a network."""
import os
from pathlib import Path
import numpy as np
from scipy.special import expit,ndtr
from base39 import export
from mx_flow import result

PREFIXES=("coast","brake","reverse","strong")
ACTIONS=np.array([-1.5,-1.,-.5,0.,.5,1.,1.5])
DT=.020

def dynamics(x,u,P,reverse,steps=40):
    # 20 ms zero-order hold. PD and current lag run on each object's own state.
    J,K,B,D=P
    q,w,c=x
    h=DT/steps
    peak=0.
    sq=0.
    def rate(q,w,c):
        effort=np.clip(K*(u-q)-B*w,-2.4,2.4)
        resistance=np.where(reverse,D*np.clip(w/.12,-1.,1.),D)
        return w,(c-resistance-.04*w)/J,(effort-c)/.006
    for _ in range(steps):
        dq,dw,dc=rate(q,w,c)
        a,b,d=rate(q+.5*h*dq,w+.5*h*dw,c+.5*h*dc)
        sq=sq+(c+.5*h*dc)**2/steps
        peak=np.maximum(peak,abs(c))
        q,w,c=q+h*a,w+h*b,c+h*d
    return (q,w,c),sq,np.maximum(peak,abs(c))

def collect(n,seed,steps=40):
    rng=np.random.default_rng(seed)
    # Per-parent apparatus parameters known to the analytic comparator. Only the law is hidden.
    J,K,B,D=[rng.uniform(lo,hi,(n,1,1)) for lo,hi in ((.018,.045),(14,32),(.6,1.3),(.12,.44))]
    v0=rng.uniform(.6,1.4,(n,1,1))
    mech=np.arange(2)[None,:,None].astype(bool)
    x=(np.zeros_like(v0),v0,D+.04*v0)
    g=np.array([1.,.35,-.40,-1.]) # prefix reference velocity ratio
    Q=[];I=[];PEAK=[];S=[]
    for t in range(1,5):
        u=g*(v0*(t-.5)*DT+B*v0/K)+(D+.04*v0)/K
        x,s,p=dynamics(x,u,(J,K,B,D),mech,steps)
        Q.append(x[0]);I.append(x[2]);S.append(s);PEAK.append(p)
    pre=np.stack([np.stack([a,b],-1) for a,b in zip(Q,I)],3)
    p0=np.stack(Q,3)-v0[...,None]*DT*np.arange(1,5)
    Q=[];S0=np.sum(S,0);P0=np.max(PEAK,0);S=[];PEAK=[]
    # A linear reversal followed by rest. Same target and terminal duration for all prefixes.
    x=tuple(a[...,None] for a in x)
    P=[a[...,None] for a in (J,K,B,D)]
    for i in range(1,13):
        desired=(v0*.080-.145*min(i/8.,1.))[...,None]
        v=-.145/.16 if i<=8 else 0.
        u=desired+(.5*DT+P[2]/P[1])*v+P[3]/P[1]*ACTIONS
        x,s,p=dynamics(x,u,P,mech[...,None],steps)
        Q.append(x[0]-desired);S.append(s);PEAK.append(p)
    loss=1000*np.sqrt(((p0**2).sum(3)[...,None]+np.sum(np.square(Q),0))/16.)
    energy=np.sqrt((S0[...,None]+np.sum(S,0))/16.)
    peak=np.maximum(P0[...,None],np.max(PEAK,0))
    return pre,loss,energy,peak

def expectation(gap,loss):
    # Expected total RMS in mrad, averaging optimal suffix cost under both observations.
    z,w=np.polynomial.hermite.hermgauss(48)
    vals=[]
    for sign in [-1,1]:
        p=expit(sign*.5*gap[...,None]**2+np.sqrt(2.)*z*gap[...,None])
        A=loss[:,0,:,None,:];B=loss[:,1,:,None,:]
        ix=np.argmin(A+p[...,None]*(B-A),axis=-1)
        vals.append((np.take_along_axis((B if sign==1 else A)[:,:,0,:],ix,2)@w)/np.sqrt(np.pi))
    return (vals[0]+vals[1])/2

def experiment(seed,n,folder):
    pre,loss,rms,peak=collect(n,seed)
    np.testing.assert_array_equal(pre[:,0,0],pre[:,1,0])
    both=np.mean(loss,1)
    full=loss.min(3).mean(1)
    blind=both.min(2)
    assert (blind>=full-1e-11).all()
    idp=np.arange(n)
    z=np.random.default_rng([seed,771]).normal(size=(n,2,4))
    rows=[]
    for noise in (1.,4.):
        dif=(pre[:,1]-pre[:,0])/np.array([.0015,.032])/noise
        for count in range(5):
            gap=np.sqrt(np.sum(dif[:,:,:count,:]**2,axis=(2,3)))
            info=expectation(gap,loss)
            gapval=blind-info
            # Same noise across prefix alternatives. Complete histories include timing and the prefix itself.
            dirs={"coast":np.zeros(n,int),"direct":blind.argmin(1),"information":gap.argmax(1),
                  "active":info.argmin(1),"oracle":full.argmin(1)}
            for key,idx in dirs.items():
                D=gap[idp,idx]
                pred=loss[idp,:,idx]
                common=(pred[:,0]+pred[:,1])*.5
                mask=np.argmin(common,axis=1)
                read=[];effects=[];flip=[];power=[];high=[];base_r=[];base_p=[]
                for j in [0,1]:
                    p=expit((j-.5)*D**2+D*z[:,j,count%4])
                    ix=(pred[:,0]+p[:,None]*(pred[:,1]-pred[:,0])).argmin(1)
                    read.append(pred[idp,j,ix])
                    flip.append(ix!=mask)
                    effects.append(pred[idp,j,mask]-read[-1])
                    power.append(rms[idp,j,idx,ix]);high.append(peak[idp,j,idx,ix])
                    base_r.append(rms[idp,j,idx,mask]);base_p.append(peak[idp,j,idx,mask])
                if count==0:
                    np.testing.assert_allclose(effects,0,atol=1e-10)
                for i in range(n):
                    rows.append(dict(parent=i,noise=noise,packets=count,policy=key,prefix=idx[i],
                        acc_upper=ndtr(.5*D[i]),oracle_mrad=full[i,idx[i]],masked_mrad=blind[i,idx[i]],
                        expected_mrad=info[i,idx[i]],read_mrad=(read[0][i]+read[1][i])/2,
                        changed=(int(flip[0][i])+int(flip[1][i]))/2,
                        rms_Nm=(power[0][i]+power[1][i])/2,peak_Nm=max(high[0][i],high[1][i]),
                        masked_rms_Nm=(base_r[0][i]+base_r[1][i])/2,
                        masked_peak_Nm=max(base_p[0][i],base_p[1][i])))
    export(folder/"axis.csv",rows)
    np.savez(folder/"mechanisms.npz",prefix=pre,loss=loss,rms=rms,peak=peak)
    result(dict(seed=seed,n=n,rows=len(rows),laws=2,programs=len(PREFIXES)*len(ACTIONS),
                max_abs_mrad=float(np.max(loss)),min_gap_mrad=float(np.min(blind-full))))
if __name__=="__main__":
    import sys
    experiment(int(sys.argv[1]),int(sys.argv[2]),Path(os.environ["MX_OUT"]))
