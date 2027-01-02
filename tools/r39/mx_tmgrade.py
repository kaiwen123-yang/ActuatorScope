"""Per-parent execution and mechanism-action decomposition, including masked and equal-authority controls."""
from mx_tmdev import (SOURCE_DEV,DIR,TASKS,POL,Task,verify,dep,result,export,Path,os,sys,json,np,
             locks,name,groups)
from mx_tmvalue import KIND,PREP,ACT,role
from tm_program import masks
from tc_score import paired,holm
from scipy.stats import binomtest
ALL=("hold",*POL)
TESTS=(("s111","s011"),("s111","s110"),("s111","s101"),("s111","uncross"),
       ("s111","undirected"),("s111","no_read"),("s011","common_mask"),("s111","natural"),
       ("s011","direct_price"),("s111","strict"),("s111","hold"))
def tables(split):
    assert split in ("fit","cal","dev")
    z=[];which="tmdev"if split=="dev"else "tmfork"
    for r,j in groups(split):
        with np.load(verify(DIR/which/name(r,j))/"cost.npz")as f:z.append(f["y"])
    return np.concatenate(z)
def report(y,p,out):
    n,k,h,b,a,f=y.shape
    assert (n,k,h,b,a,f)==(384,4,2,3,9,57)and p.shape==(384,4,2,len(POL))
    roots=np.repeat((4860031,4860032),192)
    scores=[];comparisons=[];opportunity=[];subjects=[];effects=[];changes=[];primary=[]
    code=np.concatenate([np.zeros_like(p[...,:1]),p],axis=3)
    for j,task in enumerate(TASKS):
        v=y[:,j].reshape(n,2,27,57)
        q=code[:,j];assert np.array_equal(q[:,0]//9,q[:,1]//9)
        z=v[np.arange(n)[:,None,None],np.arange(2)[None,:,None],q]
        baseline=z[:,:,:1];d=baseline-z
        m=masks(z,baseline)
        joint={k:(v.any(1)if k in ("high","rejected")else v.all(1))for k,v in m.items()}
        gain=d[:,:,:,0].mean(1);short=d[:,:,:,1].mean(1)
        burden=z[...,6:30]-baseline[...,6:30];rel=burden/np.maximum(1.e-10,baseline[...,6:30])
        cross=masks(y[:,j],baseline[:,:,:,None])
        for kind in ("strict","task","full","window"):
            a0=cross[kind]
            opportunity.append(dict(task=task,kind=kind,n=n,
                 both_common=int(a0.all(1).any((1,2)).sum()),same_preparation=int(a0.any(-1).all(1).any(1).sum()),
                 any_per_mechanism=int(a0.any((2,3)).all(1).sum()),independent_arms=int(a0.any((2,3)).sum()),
                 natural_only=int(a0[:,:,0].any(2).all(1).sum())))
        for c,k in enumerate(ALL):
            a=q[:,:,c];swap=a[:,0]!=a[:,1]
            scores.append(dict(task=task,method=k,n=n,changed=int((a!=0).any(1).sum()),probed=int((a[:,0]//9!=0).sum()),
                    responds=int(swap.sum()),**{("task_ok" if k0=="task" else k0):int(t[:,c].sum())for k0,t in joint.items()},
                    cell_full=int(m["full"][:,:,c].sum()),path=2*n,whole_gain=gain[:,c].mean(),
                    window_gain=short[:,c].mean(),measured=z[:,:,c,0].mean(),window_error=z[:,:,c,1].mean(),
                    peak_pct=100*rel[:,:,c].max(),max_I_mA=1.e3*burden[:,:,c,np.r_[0:6,12:18]].max(),
                    max_T_mNm=1.e3*burden[:,:,c,np.r_[6:12,18:24]].max()))
            for w in range(6):
                e=burden[:,:,c,w::6]
                changes.append(dict(task=task,method=k,joint=w+1,parents=n,
                    rms_up=int((e[:,:,:2]>1.e-7).any((1,2)).sum()),peak_up=int((e[:,:,2:]>1.e-7).any((1,2)).sum())))
            if k in ("s111","s011","s110","s101","no_read","natural","strict"):
                for l in range(n):
                    subjects.append(dict(task=task,parent=l%192,root=roots[l],method=k,
                        prep=int(a[l,0]//9),low=int(a[l,0]%9),high=int(a[l,1]%9),task_ok=int(joint["task"][l,c]),
                        full=int(joint["full"][l,c]),over5=int(joint["high"][l,c]),
                        whole=round(gain[l,c],9),window=round(short[l,c],9)))
        for l,r in TESTS:
            ix,iy=map(ALL.index,(l,r))
            first=(q[:,0,ix]//9!=q[:,0,iy]//9)
            for key,table in (("full",joint["full"]),("task",joint["task"]),("high",joint["high"]),
                              ("whole",gain),("window_err",short)):
                delta=table[:,ix].astype(float)-table[:,iy]
                record=dict(task=task,left=l,right=r,metric=key,pre_changed=int(first.sum()),
                       changed=int((q[:,:,ix]!=q[:,:,iy]).any(1).sum()),
                       **paired(delta,np.arange(n),roots,key in ("full","task","high")))
                comparisons.append(record)
                if key=="full"and (l,r)in TESTS[:2]:primary.append(record)
        # Benefit from observations when holding each preparation fixed, and their difference.
        for endpoint,v0 in (("whole",gain),("window",short)):
            A,N,B,C=[v0[:,ALL.index(k)]for k in ("s111","s011","no_read","common_mask")]
            total=A-N;physical=B-C;information=(A-B)-(N-C)
            assert abs(total-physical-information).max()<1.e-9
            for label,signal in (("total",total),("fixed",physical),("increment",information),("read",A-B)):
                effects.append(dict(task=task,measure=endpoint,kind=label,**paired(signal,np.arange(n),roots,False)))
    holm(primary)
    for f,v in (("scores",scores),("tests",comparisons),("upper",opportunity),("subjects",subjects),("gain",effects),("axes",changes)):
        export(out/(f+".csv"),v)
    return dict(tasks=TASKS,methods=ALL,n=n,opportunities=len(opportunity),logical=n*4*2*len(ALL))
def plan():
    f=SOURCE_DEV+("mx_tmgrade.py","tc_score.py",DIR/"tmdev/summary/done.json",
         *(DIR/"tmdev"/name(r,j)/"done.json"for r,j in groups("dev")))
    return dict(summary=Task("mx_tmgrade.py",files=f))
if __name__=="__main__":
    with np.load(locks()/"picked.npz")as f:p=f["decision"].astype(int)
    result(report(tables("dev"),p,Path(os.environ["MX_OUT"])))
