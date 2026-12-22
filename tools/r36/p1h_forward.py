"""Offline P1H forecasting. One estimate, any number of four-command batches.
No device access. Known rest at the start of the 48-event record is required.
"""
import time, sys,json
import torch as t
import numpy as np
import p1h_net as net
from p1h_net import h,b,p,H,T

def checked(view):
    assert set(view)=={'commands','rx','valid'}
    u,y,m=(view[k]for k in ('commands','rx','valid'))
    assert u.ndim==2 and u.shape[1]==48 and y.shape==m.shape==(len(u),48,3)
    assert np.isfinite(u).all() and np.isin(m,[0,1]).all() and np.isfinite(y[m==1]).all()
    return dict(commands=u.copy(),rx=np.where(m==1,y,0.),valid=m.copy())
class Forecaster:
    """State support is determined entirely before seeing any candidate."""
    @t.inference_mode()
    def __init__(self,view,model):
        self.visible=checked(view)
        self.u=T(self.visible['commands'])
        # The nonlinear search used 512-row chunks. Small CUDA batched factorizations
        # can change the discrete winner after several iterations. Pin solver layout.
        chunks=[];n=len(self.u)
        for i in range(0,n,512):
            number=min(512,n-i)
            rows=i+(np.arange(512)%number)
            chunks.append(h.fit({k:v[rows]for k,v in self.visible.items()})[:number])
        self.theta=t.cat(chunks,0)
        # Build a history-only record, discarding a fixed dummy suffix on the batched kernel.
        zeros=self.u.new_zeros((len(self.u),4,10))
        full=h.physical(self.theta,T(h.ETA)[None])
        tape,_=p.simulate(full,self.u,zeros,sub=4)
        residual=(tape[...,:3]-T(self.visible['rx'])[:,None])*T(self.visible['valid'])[:,None]
        cost=h.r.rloss(residual)
        obs,prior=net.features(self.visible,dict(theta=self.theta,history=tape,cost=cost))
        self.prob=model(obs,prior)
        self.params,clock,self.wide=h.r.clock(self.theta)
        self.params[:,:,8]=T(h.ETA).repeat_interleave(7)[None]
        self.mass=clock*self.prob[:,:,None]
        self.broad=self.wide*self.prob[:,:,None]
        t.testing.assert_close(self.mass.sum((1,2)),t.ones_like(self.mass[:,0,0]))
    @t.inference_mode()
    def rollout(self,plans):
        assert plans.shape==(len(self.u),4,10) and np.isfinite(plans).all()
        _,roll=p.simulate(self.params,self.u,T(plans),sub=4)
        curves=roll.view(len(self.u),5,7,4,10,9)[...,:6]
        mean=(curves*self.mass[...,None,None,None]).sum((1,2))
        action=curves[:,:,:,1:]-curves[:,:,:,:1]
        diff=mean[:,1:]-mean[:,:1]
        var=((action-diff[:,None,None])**2*self.mass[...,None,None,None]).sum((1,2))
        # Rows of zero mass in BOTH clock laws are invalid padding.
        return dict(predicted=mean,effect=diff,spread=var.sqrt(),members=curves,
                    mass=self.mass,wide_mass=self.broad)
def verify():
    net.setup(4311)
    model,_=net.load('graph',4311)
    data=h.get('pilot')
    view={k:v[:32] for k,v in b.visible(data).items()}
    plans=data['plans'][:32].copy()
    state=Forecaster(view,model)
    stored=h.get('pilot',True)
    t.testing.assert_close(state.theta,T(stored['theta'][:32]),atol=2.e-6,rtol=2.e-6)
    result=state.rollout(plans)
    expect=net.integrate(state.prob,T(stored['physical'][:32]))
    t.testing.assert_close(result['predicted'],expect,atol=2.e-6,rtol=2.e-6)
    order=[2,0,3,1]
    perm=state.rollout(plans[:,order])
    t.testing.assert_close(perm['predicted'],result['predicted'][:,order],rtol=1e-6,atol=1e-6)
    plans[:,1,6:]*=-2.
    alt=state.rollout(plans)
    t.testing.assert_close(alt['predicted'][:,1,:6],result['predicted'][:,1,:6])
    assert (alt['predicted']-result['predicted']).abs().max()>.01
    try:checked(dict(view,params=data['params']))
    except AssertionError:pass
    else:raise RuntimeError('forbidden channel')
    # Same raw input, same evidence, candidate labels never passed.
    identity=checked(view);identity['valid'][:,-4:,2]=0.
    missing=checked(identity)
    identity['rx'][:,-4:,2]=np.nan
    np.testing.assert_array_equal(missing['rx'],checked(identity)['rx'])
    dt=[]
    # Single parent warm runtime includes history search, refit, five hypotheses and four rollouts.
    for i in range(7):
        t.cuda.synchronize();tic=time.perf_counter()
        obs=Forecaster({k:v[i:i+1]for k,v in view.items()},model)
        q=obs.rollout(plans[i:i+1])
        _=q['predicted'].cpu().numpy()
        if i>0:dt.append(1000*(time.perf_counter()-tic))
        t.testing.assert_close(obs.theta,state.theta[i:i+1],atol=2.e-6,rtol=2.e-6)
        t.testing.assert_close(q['predicted'],alt['predicted'][i:i+1],atol=2.e-6,rtol=2.e-6)
    out=dict(scope='pilot parity only',n=32,seed=4311,hardware=False,sealed=False,
             solver_rows=512,single_checks=7,prefix=True,reorder=True,unknown_blocked=True,missing_mask=True,
             max_abs=float((result['predicted']-expect).abs().max()),
             warm_ms=dict(n=len(dt),median=float(np.median(dt)),p95=float(np.percentile(dt,95)),
                          above20=int((np.array(dt)>20).sum())),
             stamps=[*net.sources(),p.co.sha(__file__),p.co.sha(net.path('graph',4311))])
    p.co.write(H/'reports'/'forward.json',out)
    print(out)
if __name__=='__main__':verify()
