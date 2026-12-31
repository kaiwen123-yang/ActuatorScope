"""Aligned causal packet readouts on the no-additional-action branch.
A fresh replay has to reproduce the original outcome and trajectory before use."""
from zy_observe import CLOCKS,history,OBSFILES
from zs_read import files,READ
from zs_basis import GROUP,sw_sample,load_control,weigh,keys,prep_code,person,plant
from mx_flow import Task,verify,DIR,result,dep
from pathlib import Path
import os,sys,numpy as np,json
N=12
YF=READ+OBSFILES+("mx_zydata.py",)
def batches(part):return [part+str(i)for i in range(0,GROUP[part][1],N)]
def block(part,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];r=GROUP[part][0];error=0.;rows=[]
    for h in range(j,j+N):
        i=person(part,h);s=sw_sample(r,i);tap=prep_code(part,h);regimes=[]
        for key in keys(i):
            q=[history(s,m,w,r,key,tap=tap,rep=rep)for rep in range(2)]
            obs,score,tr=map(np.stack,zip(*q))
            np.testing.assert_array_equal(obs[0,0],obs[1,0])
            regimes.append((obs,score,tr))
        obs,score,tr=map(np.stack,zip(*regimes));rows.append(obs)
        # Only after recording all allowed observations. Outcome labels serve solely as assertions.
        with np.load(verify(DIR/"zsdata"/(part+str(h//2*2)))/"teacher.npz")as f:
            error=max(error,float(abs(score-f["y"][h%2,:,:,0]).max()),
                          float(abs(tr[:,:,25:]-f["hold"][h%2]).max()))
        plant.robot.cache_clear()
    assert np.isfinite(rows).all()and error<1.e-8,error
    np.savez(out/"sensors.npz",history=np.asarray(rows,dtype="f"))
    result(dict(n=N,samples=4*N,gap=error,dim=obs.shape[-1]))
def plan():
    jobs={}
    for part,(_,n)in GROUP.items():
        for j in range(0,n,N):
            f=YF+tuple(DIR/"zsdata"/(part+str(k))/"done.json"for k in range(j,j+N,2))
            jobs[part+str(j)]=Task("mx_zydata.py",(part,j),files=f)
    jobs["summary"]=Task("mx_zydata.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        values=[json.loads((dep(t)/"result.json").read_text())for p in GROUP for t in batches(p)]
        assert len({z["dim"]for z in values})==1
        result(dict(n=sum(t["n"]for t in values),calls=sum(t["samples"]for t in values),
                    dim=values[0]["dim"],gap=max(t["gap"]for t in values),clocks=CLOCKS.tolist()))
    else:block(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
