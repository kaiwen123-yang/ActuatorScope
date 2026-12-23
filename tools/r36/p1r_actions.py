"""C: compare fixed prospective actions from one posterior without reading the teacher."""
import numpy as np
def load_cost(y):
    return 1000.*np.sqrt(np.mean(y[...,3].astype(float)**2,axis=-1))
def burden(y):
    # Four dimensions for the task tail, then four over the entire charged horizon.
    def four(v):
        return np.stack([fun(v[...,i].astype(float)) for i in (5,4)for fun in (
            lambda x:np.max(np.abs(x),axis=-1),lambda x:np.sqrt(np.mean(x*x,axis=-1)))],-1)
    return np.concatenate([four(y[...,-10:,:]),four(y)],-1)
def choose(y,constrained):
    merit=load_cost(y[...,-10:,:])
    if constrained:
        b=burden(y)
        feasible=np.all(b<=b[:,:1]+1.e-8,axis=-1)
        assert feasible[:,0].all()
        merit=np.where(feasible,merit,np.inf)
    return merit.argmin(1)
def pick(traces,index):return traces[np.arange(len(index)),index]
def outcome(y,index):
    # Teacher accessed for evaluation only. All methods are charged for the same frame count.
    chosen=pick(y,index)
    base=y[:,0]
    actual=load_cost(chosen[:,-10:])
    optimal=load_cost(y[:,:,-10:]).min(1)
    nominal=load_cost(base[:,-10:])
    b=burden(chosen)
    b0=burden(base)
    return dict(tracking=actual,full=load_cost(chosen),burden=b,excess=b-b0,
                exceeded=(b>b0+1.e-7).any(1).astype(float),gain=nominal-actual,
                regret=actual-optimal,nonzero=(index!=0).astype(float),
                wrong=(index!=choose(y,False)).astype(float))
def summary(truth,pred):
    assert truth.shape==pred.shape and truth.ndim==4
    return {name:outcome(truth,choose(pred,opt)) for name,opt in [('open',False),('guard',True)]}
def rms(x):return np.sqrt((x*x).mean((-1,-2)))
def effects(y):
    a=y[...,3].astype(float)*1000.
    return a[...,1:,:]-a[...,:1,:]
def paired(a):return (a[::2]+a[1::2])/2
def metrics(y,pred):
    # [rows,3,4,10,6]. Return per-parent vectors, not individual-frame replicates.
    e=effects(pred)-effects(y)
    a=rms(e)
    diff=pred.astype(float)-y
    fields=dict(main=paired(a),changed=a[1::2],stable=a[::2],interaction=rms(e[1::2]-e[::2]),
        amplitude=rms((effects(pred)[1::2]-effects(pred)[::2])),
        by_time=paired(np.sqrt(np.mean(e**2,axis=2))))
    for k,i,scale in [('absolute',3,1000.),('shaft',4,1.),('current',5,1.),('sensor',0,1000.),('rpm_rad_s',1,1.)]:
        fields[k]=paired(rms(diff[...,i]*scale))
    for name,index in [('shaft_peak',4),('current_peak',5)]:
        fields[name]=paired(abs(np.max(abs(pred[...,index]),-1)-np.max(abs(y[...,index]),-1)).mean(2))
    fields['zero']=rms(effects(y)[1::2]-effects(y)[::2])
    for mode,stats in summary(y[:,-1],pred[:,-1]).items():
        for key,val in stats.items():fields[mode+'_'+key]=paired(val)
    return fields
