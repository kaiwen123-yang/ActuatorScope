"""Full 12-cell winners: new sensor paths 2..65. Evaluate paired main and winning rules."""
import os,sys,json
from pathlib import Path
import numpy as np
from mx_zltrial import SCHEMES,tag,load_control,weigh,sw_sample,plant,episode,wrap,Task,DIR,verify,dep,result,joint_contact,export
CASES=[(4090031,9,3),(4090032,49,3),(4090032,52,3),(4090032,57,5)]
def job(case,b,out):
    r,i,k=CASES[case];v=tag(r,i)
    with np.load(verify(DIR/"zltrial"/v)/"sealed.npz")as f:mv=f["move"][:,[0,k,4]]
    m=load_control(["fuse"]);w=weigh();s=sw_sample(r,i)
    y=np.stack([[[[episode(s,m,wt[0],r,i,z=wrap(z),rep=t,sub=sub)["y"]for z in moves]for sub in (2,4)]
         for wt,moves in zip(w,mv,strict=True)]for t in range(b,min(b+3,66))])
    assert np.isfinite(y).all()
    if b==0:
        with np.load(verify(DIR/"zltrial"/("act"+v))/"actual.npz")as f:original=f["y"][:,:,[0,k,4]]
        old=original.reshape(3,2,2,3,40).transpose(1,0,2,3,4)
        np.testing.assert_array_equal(y[:2],old)
    np.savez(out/"test.npz",y=y)
    result(dict(root=r,parent=i,first=b,calls=18*len(y)))
def summarize(out):
    rows=[];channels=[]
    for c,(r,i,k)in enumerate(CASES):
        y=np.concatenate([np.load(dep(f"p{c}_{b}")/"test.npz")["y"]for b in range(0,66,3)])
        assert y.shape==(66,3,2,3,40)
        for j,l in enumerate((k,4),1):
            a=y[2:,:,:,j];base=y[2:,:,:,0]
            ok=joint_contact(a,base)
            gain=base[...,1]-a[...,1]
            count=lambda x:int(x.all((1,2)).sum())
            rows.append(dict(root=r,parent=i,arm=SCHEMES[l],n=64,task=count(ok["task"]),
                  joint=count(ok["joint"]),large=count(ok["joint"]&(gain>.01)),
                  over5=int(ok["over5"].any((1,2)).sum()),min_N=gain.min(),mean_N=gain.mean()))
            for h in (0,1,2,3,4,5,6,*range(16,40)):
                d=a[...,h]-base[...,h]
                mask=d>=-1.e-7 if h<2 else d>1.e-7
                channels.append(dict(root=r,parent=i,arm=SCHEMES[l],channel=h,n=64,
                         affected=int(mask.any((1,2)).sum()),worst=d.max()))
    export(out/"rep.csv",rows);export(out/"channel.csv",channels)
    result(dict(calls=len(CASES)*66*18,n=len(CASES),replayed_conditions=len(CASES)*2*18))
def plan():
    f=("mx_zltrial.py","zk_io.py","zl_path.py","qx_stats.py",DIR/"zltrial/summary/done.json")
    jobs={f"p{c}_{b}":Task("mx_zlrepeat.py",(c,b),files=f+
          (DIR/"zltrial"/tag(r,i)/"done.json",DIR/"zltrial"/("act"+tag(r,i))/"done.json"))
          for c,(r,i,_)in enumerate(CASES)for b in range(0,66,3)}
    jobs["summary"]=Task("mx_zlrepeat.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summarize(out)
    else:job(int(sys.argv[1]),int(sys.argv[2]),out)
