"""Post-hoc simulator-only diagnoses: timestamp vs mechanism mismatch, with no trainable model."""
import numpy as np
import torch as t
from pathlib import Path
import p1g_score as s
from p1g_score import p,r,b,H,T
@t.inference_mode()
def analyze(tag):
    d=p.get(tag);g=r.read(tag)
    u=T(d['commands']);plan=T(d['plans']);theta=T(d['params'])[:,None,:].contiguous()
    fitted=r.real(T(g['estimate'][:,:4]))
    estimate=np.array(g['estimate'][:,0],dtype=float)
    nominal=fitted.clone()
    nominal[:,:,6:]=theta[:,:,6:]
    clocks=nominal.clone();clocks[:,:,8]=0.
    restore=fitted.clone();restore[:,:,8]=theta[:,:,8]
    truthful=theta.clone();truthful[:,:,8]=0.
    # Use all admissible splits with the true sum, but without knowing its actual split.
    z=(theta[:,:,0:7].clone()-T(r.L))/(T(r.U)-T(r.L))
    z[:,:,6]=(theta[:,:,6:8].sum(2)-1.)/23
    phi,pn,pw=r.clock(z);phi[:,:,8]=theta[:,:,8]
    splits=p.simulate(phi,u,plan,sub=4)[1]
    x={'sum_only_nominal':(splits*pn[:,0,:,None,None,None]).sum(1),
       'sum_only_broad':(splits*pw[:,0,:,None,None,None]).sum(1)}
    for name,v in [('fit_clock_known',clocks),('fit_both_known',nominal),
                   ('truth_minus_second',truthful),('full_teacher_midpoint',theta)]:
        x[name]=p.simulate(v,u,plan,sub=4)[1].mean(1)
    # Physical peak diagnostic is defined only on teacher sampling points.
    y=d['truth'][...,:6]
    report={}
    for k,result in x.items():
        e=s.metric(y,result.cpu().numpy()[...,:6]);report[k]={key:e[key].mean().item() for key in ('primary','q_mrad','encoder_mrad','shaft_Nm')}
    src=d['params']
    err=np.abs(estimate*(np.array(r.U)-r.L)+r.L-np.c_[src[:,:6],src[:,6:8].sum(1)])
    report['mae_first']=err.mean(0).tolist()
    report['total_lag_exact']=float(np.mean(np.rint(err[:,6])==0))
    report['n']=len(y)
    print(tag,[round(v['primary'],6) for v in report.values()if isinstance(v,dict)],report['total_lag_exact'],flush=True)
    return report
if __name__=='__main__':
    b.setup()
    tags=(*p.TEST,*p.STRESS)
    values={tag:analyze(tag)for tag in tags}
    p.co.write(H/'reports'/'diagnosis.json',dict(scope='development diagnostic with privileged labels',hardware=False,
           sealed=False,code=[*r.src(),p.co.sha(s.__file__),p.co.sha(__file__)],scores=values))
