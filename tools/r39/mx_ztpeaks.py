"""Never infer interval extrema from millisecond frame means or start samples.
Recover within-step maxima and their derivatives from all integration stages."""
from mx_ztbasis import N,batches,TF
from zs_basis import (GROUP,FILES,EPS,PEAK,person,prep_code,keys,plant,sw_sample,ensemble,collect,
                  record,load_control,weigh,DIR,basis,matrix,np)
from zk_solve import sim,wave
from mx_flow import Task,result,dep
from pathlib import Path
import os,sys,json
PF=TF+("mx_ztpeaks.py",)
def peaks(w):
    # Each C++ segment covers ten milliseconds and includes both Runge-Kutta stages.
    # Project the pulse basis directly in two sweeps; every group has its own gradient.
    B=np.pad(basis(),((0,0),(0,6)))
    chunks=[];check=[]
    for j in (0,8):
        q=sim(w,basis=np.ascontiguousarray(B[:,j:j+8]),log=j==0)
        raw=q["segments"].reshape(39,5,13,49)
        pos=raw[:,:,:,0].argmax(1)
        winner=raw[np.arange(39)[:,None],pos,np.arange(13)]
        if not j:
            omega=winner[:,:,0].copy();fine=wave(q["h"],w["args"][4])[:,30:43]
            assert (omega>=fine-1.e-10).all()
            np.testing.assert_allclose(omega.max(0),q["y"][PEAK],rtol=1.e-10,atol=1.e-11)
        else:np.testing.assert_array_equal(omega,winner[:,:,0])
        chunks.append(winner[:,:,1:]);check.append(q["G"][PEAK])
    grad=np.concatenate(chunks,-1)[:,:,:60]
    verify=grad[omega.argmax(0),np.arange(13)]
    error=abs(verify-np.concatenate(check,-1)[:,:60]).max()
    assert error<1.e-7,error
    return omega,grad,fine,error
def work(part,i,m,c,n):
    r=GROUP[part][0];p=person(part,i);s=sw_sample(r,p);pack=[]
    for k in keys(p):
        a,d=collect(s,m,c,r,k,prep_code(part,i))
        v,ctx,past,*_=record(a,d,n)
        pack.append(peaks(v)+(past,))
    plant.robot.cache_clear()
    return tuple(map(np.stack,zip(*pack)))
def trace(part,i,out):
    m=load_control(["fuse"]);c=weigh()[0][0];n=ensemble("joint")
    peak,jac,frame,err,past=map(np.stack,zip(*(work(part,j,m,c,n)for j in range(i,i+N))))
    assert np.isfinite(jac).all()
    np.savez(out/"peaks.npz",peak=peak,frame=frame,jac=jac.astype("f"),past=past)
    result(dict(n=N,first=i,part=part,max_grad=float(err.max())))
def plan():
    jobs={p+str(i):Task("mx_ztpeaks.py",(p,i),files=PF)for p,(_,n)in GROUP.items()for i in range(0,n,N)}
    jobs["summary"]=Task("mx_ztpeaks.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        values=[json.loads((dep(t)/"result.json").read_text())for k in GROUP for t in batches(k)]
        result(dict(n=sum(x["n"]for x in values),grad_max=max(x["max_grad"]for x in values)))
    else:trace(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
