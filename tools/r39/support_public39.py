"""Independent force and cross-arm specificity controls on public data."""
import argparse
import csv
from pathlib import Path
from itertools import islice
import numpy as np
from arm_stopping39 import hold_ranges, table, sha, ridge
from public11.records import kr300, ur5


def skew(x):
    a,b,c=x
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])


def design(gravity):
    F=np.zeros((6,10))
    F[:3,0]=gravity
    F[:3,4:7]=np.eye(3)
    F[3:,1:4]=-skew(gravity)
    F[3:,7:]=np.eye(3)
    return F


def calibrate(fn):
    assert sha(fn)=="742411fc66461bff69e472de020febd11456b1338130607da5f114583b593aef"
    raw=np.loadtxt(fn,skiprows=1,delimiter=",")
    assert raw.shape==(24,18)
    g=raw[:,6:9]
    np.testing.assert_allclose(g,-9.82085*raw[:,15:18],atol=1e-6)
    axis=np.argmax(abs(g),axis=1)
    mask=(axis+1)*np.sign(g[np.arange(len(g)),axis])
    x=np.stack([design(u) for u in g])
    z=raw[:,:6]
    for label in np.unique(mask):
        test=mask==label
        assert test.sum()==4
        X=x[~test].reshape(-1,10)
        w,_,rank,_=np.linalg.lstsq(X,z[~test].ravel(),rcond=None)
        assert rank==10
        trial=x[test]@w
        b=z[~test].mean(0)
        for method,pred in (("constant",b),("gravity_bias",trial)):
            err=pred-z[test]
            size=lambda a:np.sqrt(np.mean(np.sum(a*a,axis=1)))
            yield dict(held_direction=int(label),n=int(test.sum()),method=method,
                       force_rms=size(err[:,:3]),moment_rms=size(err[:,3:]),
                       fitted_mass=w[0] if method=="gravity_bias" else "NA",
                       com_radius=np.linalg.norm(w[1:4])/abs(w[0]) if method=="gravity_bias" else "NA")


def dual(folder):
    # First eleven blocks only. Both executions of each reference stay in the same split.
    for i,r in enumerate(islice(kr300(folder),66)):
        assert r.meta["block"]<=11 and r.group=="source"
        tau=r.aux[::5,:3]
        gap=r.aux[::5,6:9]
        rotor=r.q[::5,:3]+gap
        v=np.diff(rotor,axis=0,prepend=rotor[:1])/.02
        z=np.stack([tau,rotor,v,np.sign(v),np.roll(tau,1,axis=0),
                    np.roll(v,1,axis=0),np.roll(tau,2,axis=0),np.roll(v,2,axis=0)],2)
        yield r.meta["block"],z[2:],gap[2:]


def kr_results(folder):
    blocks,x,y=map(np.array,zip(*dual(folder)))
    assert x.shape[:3]==(66,3018,3)
    for h in range(1,12):
        test=blocks==h
        assert test.sum()==6
        for count,label in ((0,"mean"),(1,"moment"),(2,"moment_pose"),(4,"plus_speed"),(8,"plus_history")):
            pred=np.zeros_like(y[test])
            for j in range(3):
                if count:
                    pred[:,:,j]=ridge(x[~test,:,j,:count].reshape(-1,count),y[~test,:,j].ravel(),
                                      x[test,:,j,:count].reshape(-1,count),.001).reshape(6,-1)
                else:
                    pred[:,:,j]=y[~test,:,j].mean()
            error=1000*(pred-y[test])
            yield dict(block=h,reads=error.shape[0]*error.shape[1],method=label,
                       gap_rms_mrad=np.sqrt(np.mean(error**2)),
                       **{f"q{i+1}_mrad":np.sqrt(np.mean(error[:,:,i]**2))for i in range(3)})


def ur_comparison(folder):
    sums={a.split()[1]:a.split()[0]for a in (folder.parent/"SHA256SUMS").read_text().splitlines()}
    groups=[]
    for r in ur5(folder):
        assert r.digest==sums["P11/"+r.key+".csv"]
        poses={}
        for i,j in hold_ranges(r.t,r.u,25):
            key=tuple(np.round(r.u[i],4))
            error=np.median(r.q[j-19:j],axis=0)-r.u[i]
            poses.setdefault(key,[]).append(error)
        groups.append((r.group,poses))
    common=sorted(set.intersection(*(set(a) for _,a in groups)))
    assert len(groups)==18 and len(common)>0
    for i,key in enumerate(common):
        for group in sorted({r[0]for r in groups}):
            files=[a[key]for tag,a in groups if tag==group]
            assert len(files)==3
            values=1000*np.stack([np.mean(f,axis=0)for f in files])
            yield dict(pose=i+1,group=group,n_files=3,n_events=sum(map(len,files)),
                       **{f"e{k+1}":values[:,k].mean()for k in range(6)},
                       within_rms=np.sqrt(np.mean((values-values.mean(0))**2)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pub","fts","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    assert __debug__
    for name,data in (("arm_wrench",calibrate(a.fts)),("arm_dual",kr_results(a.pub/"P11")),
                      ("arm_matched",ur_comparison(a.pub/"P11"))):
        rows=list(data)
        table(a.out,name+".csv",rows)
        print(name,len(rows),rows[0])
