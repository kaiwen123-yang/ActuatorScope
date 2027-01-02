"""Joint control statistics. One row per physical parent. Full 12-condition intersection is immutable."""
from dx_contactctl import joint_contact,DRY
from scipy.stats import binomtest
import numpy as np
from qx_stats import export

def interval(x,I,roots,seed=82177,n=8192):
    rng=np.random.default_rng(seed)
    z=np.zeros(n)
    for r in np.unique(roots[I]):
        g=I[roots[I]==r]
        z+=x[g][rng.integers(0,len(g),size=(n,len(g)))].sum(1)
    return np.quantile(z/len(I),[.025,.975])
def paired(d,indices,roots,discrete):
    q=d[indices];up=int((q>0).sum());dn=int((q<0).sum())
    lo,hi=interval(d,indices,roots)
    p=(binomtest(up,up+dn).pvalue if up+dn else 1.)if discrete else ""
    return dict(n=len(q),higher=up,lower=dn,delta=q.mean(),low=lo,high=hi,p=p,holm="")
def holm(rows):
    assert rows and all(type(q["p"])!=str for q in rows)
    y=0.
    for i,r in enumerate(sorted(rows,key=lambda a:a["p"])):
        y=max(y,min(1.,(len(rows)-i)*r["p"]));r["holm"]=y
def evaluate(y,names,pop,tests,primary=2):
    assert len(set(pop))==len(pop) and len(set(names))==len(names)and names[0]=="hold"
    assert y.shape==(len(pop),12,len(names),40) and np.isfinite(y).all()
    b=y[:,:,:1];m=joint_contact(y,b)
    diff=y-b;d=diff[...,16:];z=d/np.maximum(1.e-12,b[...,16:])
    g=-diff[...,1]*1000.;ok=m["joint"]
    allof=lambda a:a.all(1)
    task=allof(m["task"]);burden=d>DRY
    v=dict(force=allof(m["force"]),xy=allof(m["kinematic"]),task=task,
           rms=task&~burden[...,:12].any((1,3)),peaks=task&~burden[...,12:].any((1,3)),
           joint=allof(ok),large=allof(ok&(g>10.)),high=m["over5"].any(1))
    assert np.array_equal(v["joint"],v["rms"]&v["peaks"])
    vals=dict(slide_mN=g.mean(1),force_mN=-diff[...,0].mean(1)*1000.,min_slide_mN=g.min(1),
              xy_slide_um=-diff[...,3].mean(1)*1000.,worst_pct=z.max((1,3))*100.,
              max_current_mA=np.maximum(0.,d[...,np.r_[0:6,12:18]]).max((1,3))*1000.,
              max_torque_mNm=np.maximum(0.,d[...,np.r_[6:12,18:24]]).max((1,3))*1000.)
    roots,index=np.array(pop).T
    parents=[];groups=[];pairs=[];correct=[];risk=[];ceiling=[]
    for j,k in enumerate(names):
        for h,(r,i)in enumerate(pop):
            parents.append(dict(root=r,parent=i,method=k,**{w:int(a[h,j])for w,a in v.items()},
                        cells=int(ok[h,:,j].sum()),**{w:a[h,j]for w,a in vals.items()}))
    groupspec=[("all",index>=0),("play",index%4==2),("reversal",index%4==3)]
    groupspec.extend((str(r),roots==r)for r in np.unique(roots))
    for u,mask in groupspec:
        I=np.flatnonzero(mask)
        if not len(I):continue
        for j,k in enumerate(names):
            groups.append(dict(group=u,method=k,n=len(I),**{w:int(a[I,j].sum())for w,a in v.items()},
                    cells=int(ok[I,:,j].sum()),**{w:(a[I,j].max()if w.startswith(("worst","max_"))else a[I,j].mean())for w,a in vals.items()}))
            for t in range(6):
                bad=burden[I,:,j,t::6].any((1,2));high=(d[I,:,j,t::6]>.05*b[I,:,0,16+t::6]+DRY).any((1,2))
                sole=task[I,j]&bad&~burden[I,:,j][:,:,np.arange(24)%6!=t].any((1,2))
                risk.append(dict(group=u,method=k,axis=t+1,n=len(I),increased=int(bad.sum()),high=int(high.sum()),
                     sole_block=int(sole.sum()),rms=int(burden[I,:,j,t:12:6].any((1,2)).sum()),
                     peak=int(burden[I,:,j,t+12::6].any((1,2)).sum())))
        for metric,hits in (("task",m["task"]),("joint",ok),("large",ok&(g>10.))):
            ceiling.append(dict(group=u,metric=metric,n=len(I),one=int(hits[I].all(1).any(1).sum()),
                                each=int(hits[I].any(-1).all(1).sum())))
        for t,(l,r)in enumerate(tests):
            for metric in ("joint","task","high","slide_mN"):
                a=v[metric]if metric in v else vals[metric]
                x=a[:,names.index(l)].astype(float)-a[:,names.index(r)]
                rec=dict(group=u,left=l,right=r,metric=metric,**paired(x,I,roots,metric in v))
                if t<primary and metric=="joint"and u=="all":correct.append(rec)
                pairs.append(rec)
    if correct:holm(correct)
    return dict(scores=groups,parents=parents,tests=pairs,risk=risk,ceiling=ceiling)
def save(out,rows):
    for k,v in rows.items():export(out/(k+".csv"),v)
