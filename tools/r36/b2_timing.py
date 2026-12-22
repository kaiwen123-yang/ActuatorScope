"""Disentangle controller timing from the physical or learned response estimator."""
from common import *
import b2_valuebase as v, b2_plant as b
import numpy as np,sys
from concurrent.futures import ThreadPoolExecutor

# Fixed comparisons expressed in mrad. Choose the first eligible time, never the best future time.
THRESHOLDS=(0.,.10,.25,.50,1.,2.,3.,5.,8.)
def stop(q,mode):
    threshold,holdoff=mode
    gate=np.full(12,threshold)
    if holdoff:gate[holdoff:]=0.
    ok=(q[:,:,:,0]<-np.maximum(1e-6,gate)[None,:,None])&(q[:,:,:,1:]<=1e-8).all(-1)
    present=ok.any(-1)
    k=present.argmax(1);index=np.arange(len(q))
    a=np.where(ok,q[:,:,:,0],np.inf).argmin(2)[index,k]
    return np.where(present.any(1),k*5+a,-1)
def rows(q,y):
    values=[]
    for h in THRESHOLDS:
        for holdoff in (0,2,4,6):
            if h==0 and holdoff:continue
            chosen=stop(q,(h,holdoff));delta=v.realized(y,chosen)
            up=(delta[:,1:]>1e-10).any(1)
            values.append([float(h),holdoff,int((chosen>=0).sum()),int(up.sum()),*delta.mean(0).tolist()])
    return values
def main(tag):
    check(tag in ("dev","cal"),"no heldout search")
    verify();base,y,a,nominal,worlds,active=v.gather(tag)
    truth=v.centered(y,a)
    trials=v.candidates(worlds,a)
    t={k:rows(z,truth) for k,z in trials.items()}
    truth_ok=(truth[:,:,:,1:]<=1.e-10).all(3)
    gain=np.where(truth_ok,-truth[:,:,:,0],0.).max(2)
    can=gain>1.e-7
    best=np.where(can.any(1),gain.argmax(1),12)
    interval=[]
    for j in range(12):
        cond=can[:,j]
        interval.append(dict(tick=j,improving=int(cond.sum()),best=int((best==j).sum()),
                 gain_here=float(gain[:,j].mean()),later=float(np.where(cond,gain[:,j:].max(1)-gain[:,j],0.).mean())))
    metrics={}
    for k,z in trials.items():
        plans=v.policy(z)
        idx=np.arange(len(z));valid=plans>=0
        facts=v.realized(truth,plans)
        later=np.zeros(len(z))
        for j in range(11):
            mask=valid&(plans//5==j)
            later[mask]=gain[mask,j+1:].max(1)
        metrics[k]=dict(chose=int(valid.sum()),better_later=int((valid&(later>np.maximum(-facts[:,0],0.)+1e-7)).sum()),
                  future_bound=float(np.where(valid,np.maximum(later+facts[:,0],0.),0.).mean()),
                  missed=int(((~valid)&can.any(1)).sum()), first_index=np.bincount(plans[valid]//5,minlength=12).tolist())
    report("b2_timing_"+tag,root=b.SPLITS[tag][0],n=len(base)//6,traces=interval,turns=metrics,thresholds=t,
     labels=["threshold","release_after","accepted","higher","q_mrad","Imax","Irms","Tmax","Trms","allImax","allIrms","allTmax","allTrms"],
     source=sha(Path(__file__)))
    for name,m in t.items():
        opt=min(m,key=lambda s:s[4])
        print(tag,name,"original",m[0][:5],"minimum in sweep",opt[:5])
if __name__=="__main__":
    for t in sys.argv[1:]:main(t)
