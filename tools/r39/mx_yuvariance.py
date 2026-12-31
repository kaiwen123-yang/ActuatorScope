"""Exact accounting for the full-factorial gap; never treat the 12 cells as independent systems."""
from mx_ytpool import (EVIDENCE,METHODS,BATCH,keys,paths,one,TOP,DIR,verify,Task,result,export,np,os,sys,Path)
from dx_contactctl import joint_contact
from mx_ylgrade import bootstrap
from itertools import permutations
from collections import defaultdict
AXES=("observer","future","density")
def divide(outcomes):
    Y=np.asarray(outcomes,dtype=bool);n=len(Y)
    assert Y.shape[1:]==(3,4)
    a=Y.reshape(n,3,2,2)
    def q(mask):
        return a.all(tuple(i+1 for i in range(3)if mask>>i&1),keepdims=True).mean((1,2,3))
    v=np.stack([q(i)for i in range(8)],1);cost=np.zeros((n,3))
    for seq in permutations(range(3)):
        mask=0
        for j in seq:
            step=mask|1<<j;d=v[:,mask]-v[:,step]
            assert (d>=-1.e-12).all()
            cost[:,j]+=d/6.;mask=step
    gap=abs(cost.sum(1)-v[:,0]+v[:,-1])
    assert float(gap.max())<1.e-12 and np.array_equal(v[:,-1],Y.all((1,2)))
    return v,cost,float(gap.max())
def test():
    ix=np.arange(4096)[:,None];z=(ix>>np.arange(12))&1
    a,b,g=divide(z.reshape(-1,3,4))
    assert a[0,0]==0. and a[-1,-1]==1. and not b[0].any()and not b[-1].any()
    for j in range(3):
        p=np.indices((3,2,2))[j]>0
        v,d,_=divide(p.reshape(1,3,4))
        assert d[0,j]>0 and np.max(abs(np.delete(d[0],j)))<1.e-14
    return g
def stage_values(x):
    y=x[:,:,1:];b=x[:,:,:1];z=joint_contact(y,b)
    d=y-b
    return dict(force=z["force"],position=z["kinematic"],task=z["task"],
         rms=z["task"]&(d[...,16:28]<=1.e-7).all(-1),peaks=z["task"]&(d[...,28:40]<=1.e-7).all(-1),
         full=z["joint"],low=~z["over5"])
def batches():
    I=np.arange(len(keys(BATCH)))
    yield "all",I
    yield "fit_family",I[I%4<2];yield "new_family",I[I%4>=2]
    for j,k in enumerate(("memory","rate","play","reversal")):yield k,I[I%4==j]
    for j,k in enumerate(BATCH):yield str(k),I[144*j:144*j+144]
def report(out):
    check=test();pan=keys(BATCH);rows=[];pieces=[];pairs=[];details=[]
    X=[one(*p)for p in pan]
    y=np.stack([np.stack([x[k]for k in METHODS],2)for x in X])
    levels=stage_values(y);worst=0.
    for stage,d in levels.items():
        allrows=[]
        for j,k in enumerate(METHODS[1:]):
            v,c,g=divide(d[:,:,:,j]);worst=max(worst,g)
            allrows.append(np.column_stack((v[:,0],v[:,-1],c)))
            for name,I in batches():
                a=d[I,:,:,j];b=v[I];count=a.sum((1,2));full=int((count==12).sum())
                rows.append(dict(group=name,stage=stage,method=k,n=len(I),cells=int(count.sum()),
                   never=int((count==0).sum()),occasional=int(((count>0)&(count<12)).sum()),complete=full,
                   cell_average=b[:,0].mean(),strict=full/len(I),loss=b[:,0].mean()-full/len(I),
                   **{t:float(c[I,a0].mean())for a0,t in enumerate(AXES)}))
                pieces.extend(dict(group=name,stage=stage,method=k,mask=int(j0),n=len(I),mean=b[:,j0].mean())for j0 in range(8))
            if stage=="full":
                for idx,(r,h)in enumerate(pan):
                    bits=d[idx,:,:,j].reshape(-1)
                    details.append(dict(root=r,parent=h,method=k,mask=int(bits.astype(int)@(1<<np.arange(12))),
                      count=int(bits.sum()),**dict(zip(AXES,c[idx]))))
        a=allrows[0]-allrows[1]
        for g,I in list(batches())[:3]:
            lo,hi=bootstrap(a,I,67864)
            for j,f in enumerate(("cell","strict",*AXES)):
                pairs.append(dict(group=g,n=len(I),stage=stage,method=METHODS[1],reference=METHODS[2],metric=f,
                    delta=a[I,j].mean(),low=lo[j],high=hi[j]))
    for f,v in (("levels",rows),("subsets",pieces),("comparisons",pairs),("cells",details)):export(out/(f+".csv"),v)
    result(dict(n=len(pan),methods=4,conditions=int(np.prod(y.shape[:-1])),max_error=worst,checked=4096,error=check))
def plan():
    f=("mx_yuvariance.py","mx_ytpool.py","dx_contactctl.py","mx_ylgrade.py","mx_qxscore.py","qx_stats.py",
        TOP/"experiments/r39/yu_covariation.md",DIR/"ytpool/summary/done.json")
    f+=tuple(p for r,i in keys(BATCH)for p in paths(r//10000,r,i))
    return {"summary":Task("mx_yuvariance.py",files=f)}
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
