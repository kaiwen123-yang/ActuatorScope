"""Retrospective A diagnostics. Never exported to an input or used to tune the filter."""
import json,fcntl
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import p1r_filter as A
from p1r_data import D,co,TEST,CUTS,START,sample
def describe(tag):
    _,b,cmd,rx,h,cost=A.view(tag)
    mass=A.posterior(cost)
    inertia=np.sum(mass*b['j'][:,None],axis=-1)
    diversity=1.-np.sum(mass**2,-1)
    # Hidden values read only after the estimate has been locked.
    z,u,plans,eps,kind,rest,probe=sample(tag)
    np.testing.assert_allclose(u[:,START:],cmd,atol=2e-7)
    age=np.arange(START,161)[None,:]-z[:,16:17]
    j_true=np.where(age>0,z[:,15:16],z[:,0:1])
    error=np.abs(inertia-j_true)
    naive=np.abs(b['j'][:,:1]-j_true)
    out=dict(parents=len(z)//2,prior=float(error[:,0].mean()),fixed=float(naive[:,-1].mean()),
            expected=float(error[:,-1].mean()),diversity=diversity[:,A.OFFSETS].mean(0).tolist())
    if tag in ('up','down'):
        sign=1 if tag=='up'else -1
        # Actual motion is identical until the load switches. Error cannot be reduced by knowing the sibling.
        before=age[1::2]<=0
        np.testing.assert_allclose(inertia[1::2][before],inertia[::2][before],atol=1.e-6)
        times=z[1::2,16].astype(int)
        by_lag={}
        idx=np.arange(len(times))*2+1
        for lag in (0,1,2,4,8,16,32,48):
            i=times-START+lag
            assert (i>=0).all()and (i<inertia.shape[1]).all()
            moved=sign*(inertia[idx,i]-b['j'][idx,0])
            false=sign*(inertia[idx-1,i]-b['j'][idx-1,0])
            by_lag[str(lag)]=dict(mae=float(error[idx,i].mean()),fixed=float(naive[idx,i].mean()),
                 directional_rate=float((moved>.002).mean()),false_positive=float((false>.002).mean()),
                 paired_difference=float((moved-false).mean()))
        out['by_lag']=by_lag
    else:
        out['stable_drift']=float((np.abs(inertia[:,-1]-b['j'][:,0])>.002).mean())
    return tag,out
if __name__=='__main__':
    co.verify()
    with (D/'state'/'evidence.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(6)as pool:results=dict(pool.map(describe,TEST))
        co.write(D/'reports'/'evidence.json',dict(source=[co.sha(__file__),*A.signature()],roots=results,
            scope='retrospective effective inertia proxy only',units='kg m^2',marker=.002))
        print('EVIDENCE',len(results))
