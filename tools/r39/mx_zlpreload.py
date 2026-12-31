"""An explicit ambiguity pair, separate from the 2 N slide benchmark.
The commanded preparation is selected before any class history can reach the controller.
"""
from mx_contactid import object_trial,START,PREF,SHAPE,LOADS,KS,noise,clip_command,plant,COMPLIANCE
from mx_offset import BASE_FILES,algebra,follow,metrics,FIELDS
from mx_flow import Task,DIR,result,verify,dep
from qx_stats import export
from pathlib import Path
import os,sys,numpy as np,json
from scipy.optimize import minimize
ROOTS={"train":(4090041,192),"tune":(4090042,48),"dev":(4090043,96)}
T=np.arange(START)
def filterbank():
    # Early probes terminate before the original task has established force.
    signals={"natural":PREF,"small":PREF-.80*SHAPE,"large":PREF-2.2*SHAPE}
    for a in (.40,.65,.90,1.20):
        for length in (1,2,3):
            v=PREF.copy();v[:length*50]-=a
            signals[f"p{int(100*a)}x{length}"]=v
    signals["positive"]=PREF+.65*(T<100)
    return signals
WAVES=filterbank();NAMES=tuple(WAVES)
def prepare(tr,signal,eta,sub):
    arm=tr.arm(sub);g=arm.geo
    last=g.q0;step=g.inv[:,2]/900.+COMPLIANCE*g.J0[2]
    commands=[];v=[];reports=[];clips=0
    for t in range(0,START,50):
        j=t//50
        q=arm.x[12:18]+eta[j,:6];amps=arm.x[24:30]+eta[j,6:]
        _,gravity,_,J,p=g.terms(q);depth=g.p0[2]-p[2]
        net=J[2]@(gravity-plant.KT*amps)/(J[2]@J[2]+1.e-6)
        reports.append(np.r_[q-g.q0,amps-g.g0/plant.KT,last-g.q0,depth,net,J[2],signal[t]])
        u,hit=clip_command(g.q0-step*signal[t],last,g.q0)
        clips+=hit;v.append(arm.step(u,tr.e[t:t+50]));commands.append(u);last=u
    return np.array(reports),np.array(commands),arm,np.concatenate(v),clips
def ex(part,i,opts=None,sub=2):
    r=ROOTS[part][0];a=[];off=[];eta=noise(r,i)
    opts=NAMES if opts is None else opts
    for k in KS:
        rows=[];miss=[]
        for h in LOADS:
            tr=object_trial(r,i,k,h,"carry");rx=[];m=[]
            for name in opts:
                z=prepare(tr,WAVES[name],eta,sub)
                rx.append(z[0]);m.append(np.sum(z[3][:,50]<1.e-6))
            rows.append(rx);miss.append(m)
        a.append(rows);off.append(miss)
    return np.array(a),np.array(off)
def normalize(x):
    # Only arrived reports from the first 900 ms. No true pressure, gain, H or k as coordinates.
    h=x[...,18]*1000.;f=x[...,19]
    q=x[...,:6]*1000.;amp=x[...,6:12]
    slope=np.diff(h,axis=-1,prepend=h[...,:1])/.05
    # Residual relative to the nominal law (900 N/m, 5 N s/m).
    innovative=f-.9*h-.005*slope
    z=np.concatenate((h[...,None],f[...,None],innovative[...,None],q,amp),-1)
    return np.concatenate((z[...,:11,:].reshape(*x.shape[:-2],-1),z[...,11:,:].mean(-2),x[...,0,20:26]),-1)
def logistic(X,y):
    c=X.mean(0);s=X.std(0).clip(.001);z=(X-c)/s
    z=np.column_stack([z,np.ones(len(z))])
    def fun(w):
        v=z@w
        err=np.logaddexp(0.,v)-v*y
        p=1./(1.+np.exp(-v.clip(-100.,100.)))
        return err.sum()+2.*(w@w),z.T@(p-y)+4.*w
    a=minimize(fun,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":300,"ftol":1.e-12})
    assert np.isfinite(a.x).all()
    return c,s,a.x
def infer(model,x):
    c,s,w=model
    pred=((normalize(x)-c)/s)@w[:-1]+w[-1]
    return .4+1.2/(1.+np.exp(-pred.clip(-80.,80.)))
def learn(d):
    models=[]
    for k in range(len(NAMES)):
        f=normalize(d[:,:,:,k])
        n=f.reshape(-1,f.shape[-1])
        y=np.broadcast_to(np.array([0.,1.]),f.shape[:-1]).reshape(-1)
        models.append(logistic(n,y))
    return {f"m{i}":v for i,v in enumerate(map(np.stack,zip(*models)))}
def read(arm,X):return [X["m"+str(i)][arm]for i in range(3)]
def bid(part,i):return part+str(i)
def generate(part,i,out):
    x,t=zip(*(ex(part,v)for v in range(i,i+4)))
    x=np.stack(x);q=np.stack(t)
    gap=float(abs(x[:,:,1,0]-x[:,:,0,0]).max())
    assert gap<1.e-8
    np.savez(out/"sensed.npz",x=x);np.savez(out/"contacts.npz",off=q)
    result(dict(part=part,index=i,passive_gap=gap,preparations=q.size))
def fit(out):
    a=np.concatenate([np.load(dep(k)/"sensed.npz")["x"]for k in blocks("train")])
    m=learn(a);np.savez(out/"prior.npz",**m)
    result(dict(n=len(a),models=NAMES))
def blocks(part):return [bid(part,i)for i in range(0,ROOTS[part][1],4)]
def test(part,out):
    x=np.concatenate([np.load(dep(k)/"sensed.npz")["x"]for k in blocks(part)])
    models=dict(np.load(dep("fit")/"prior.npz"))
    scores=np.stack([infer(read(j,models),x[:,:,:,j])for j in range(len(NAMES))],-1)
    assert abs(scores[:,:,:,0]-1.).max()<1.e-6
    np.savez(out/"pred.npz",load=scores)
    result(dict(part=part,n=len(x)))
def plan():
    jobs={k:Task("mx_zlpreload.py",(part,j),files=BASE_FILES+("mx_contactid.py","mx_offset.py","qx_stats.py"))
          for part in ROOTS for j,k in zip(range(0,ROOTS[part][1],4),blocks(part))}
    jobs["fit"]=Task("mx_zlpreload.py",("fit",),tuple(blocks("train")))
    for part in ("tune","dev"):jobs["score"+part]=Task("mx_zlpreload.py",("score",part),("fit",*blocks(part)))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);mode=sys.argv[1]
    if mode=="fit":fit(out)
    elif mode=="score":test(sys.argv[2],out)
    else:generate(mode,int(sys.argv[2]),out)
