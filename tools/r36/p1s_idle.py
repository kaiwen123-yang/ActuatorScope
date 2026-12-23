"""Retrospective intervention at causally detected zero-command and restart intervals.
Signed parameters are frozen. No teacher event, load parameter or duration enters predict().
"""
import os,sys,json,fcntl,time
from pathlib import Path
import numpy as np,torch as t
import p1s_score as s
import p1t_score as other
import p1s_writes as writes
from p1s_score import co,D,C,pred,tr,q,d,read
from p1s_data import SCALE
S=('normal','heavy','up','down','joint','friction','spring',*s.REST)
T=('clock','combined','idle_j','idle_f','idle_k','idle_all','rest99')
MODES=('intact','hold','restart','both','frozen','fade','fade_wait','directional')
K=len(MODES)
REG=co.TOP/'experiments/r36/p1s_idle.md'
R=D/'idle';R.mkdir(exist_ok=True)
def sign():return [co.sha(__file__),co.sha(REG),*writes.signature(),*other.source()]
def inputs(k):
    if k in S:return tr.A.load(k,False)
    a=other.fit.reference(k)
    return tuple(a[key]for key in ('initial','prior','event','plan'))
def intervals(x):
    cmd=x[:,:,0]
    clock=t.arange(1,x.size(1)+1,device=x.device).view(1,-1)
    since=clock-(clock*(cmd!=0)).cummax(1).values
    hold=since>=8
    last=(hold*clock).cummax(1).values
    restart=(last>0)&~hold&((clock-last)<=8)
    return hold,restart,since==8
@t.inference_mode()
def predict(m,batch):
    c,x,o,p=batch;n=len(c)
    idle,early,onset=intervals(x)
    tile=lambda a:a.repeat(K,*([1]*(a.ndim-1)))
    state=m.initial(tile(c))
    m0,l0=state[0],state[3]
    move=m.drive(tile(x));encoded=m.signal(tile(o))
    pre=tile(x);actual=tile(o)
    stable=t.zeros((n,3),device=x.device)
    support=actual.clone().reshape(K,n,112,44)
    off=t.zeros_like(idle)
    masks=t.stack((off,idle,early,idle|early,t.ones_like(off),idle,idle|early,idle),0)
    for col in range(6):
        support[:,:,:,12+4*col]*=(~masks)
    # An active history can open individual directional writes when the incoming signal is inconsistent.
    sensor=tr.A.CHANNEL
    err=(o[:,:,:3]-x[:,:,1:4])*x.new_tensor(SCALE[:3]/sensor)
    mismatch=t.log1p(.25*err.square()).mean(2)
    permit=(mismatch-.25).clamp(0.,1.)
    for col in range(4):
        support[-1,:,:,12+4*col]*=t.where(early,permit,1.)
    limited=support.reshape(-1,112,44)
    for j in range(112):
        state,y,_=m.advance(state,pre[:,j],move[:,j])
        state=m.observe(state,pre[:,j],y,limited[:,j],encoded[:,j])
        slow,h,e,logit,initial=state
        stable=t.where(onset[:,j,None],(logit[-n:].sigmoid()>.8).float(),stable)
        fade=idle[:,j,None].float()*.08
        how=t.cat([t.zeros((5*n,3),device=x.device),fade.expand(-1,3),fade.expand(-1,3),fade*(1.-stable)],0)
        moved=logit+how*(l0-logit)
        parts=(m0-slow).unflatten(-1,(4,-1))
        correction=(t.nn.functional.pad(how,(0,1))[...,None]*parts).flatten(1)
        state=slow+correction,h,e,moved,initial
    future,risk=m.forecast(state,tile(p[:,2]))
    return (future.reshape(K,n,8,10,6).cpu().numpy()*SCALE,risk.reshape(K,n,8,12).cpu().numpy(),
            idle.sum(1).cpu().numpy(),early.sum(1).cpu().numpy())
def run_one(m,spec,k):
    f=R/(tr.key(spec)+'_'+k+'.npz')
    source=[*sign(),co.sha(pred.signed(spec))]
    if f.with_suffix('.json').exists():
        rec=read(f.with_suffix('.json'))
        assert rec['source']==source and rec['sha']==co.sha(f)
        return rec
    x=inputs(k);parts=[]
    for i in range(0,len(x[0]),128):
        args=tuple(t.from_numpy(v[i:i+128]).cuda()for v in x)
        parts.append(predict(m,args))
    y,r,hold,restart=[np.concatenate(z,axis=1 if i<2 else 0)for i,z in enumerate(zip(*parts))]
    if k in S:
        core=pred.forecast(spec,k);base_y=core['y'][:,2];base_r=core['risk'][:,2]
    else:
        old=('p1s_abc',24,spec[-1])
        core=other.p.forecast(old,k);base_y=core['y'][:,2];base_r=core['r'][:,2]
    np.testing.assert_allclose(y[0],base_y,rtol=.0001,atol=.00008)
    np.testing.assert_allclose(r[0],base_r,rtol=.0002,atol=.001)
    if not hold.any()and not restart.any():
        for i in (1,2,3,5,6,7):
            np.testing.assert_allclose(y[i],y[0],rtol=.0001,atol=.00008)
    # Open labels after the eight paths have been precomputed.
    raw=(d if k in S else other.d).read(k,['truth','plans'])
    truth=raw['truth'][:,2];cmd=raw['plans'][:,2];delta=C.signal(truth)
    lock=read(pred.calibrator(spec))['locks']['8']
    z={};abso={}
    action=lambda y:(y[:,1:4,:,3].astype(float)-y[:,:1,:,3])*1000.
    for i,name in enumerate(MODES):
        discrepancy=action(y[i])-action(truth)
        err=s.rms(discrepancy);paired=s.rms(discrepancy[::2]-discrepancy[1::2])
        target=paired if k in (*s.REST,'rest99')else C.paired(err)if k in ('normal','heavy')else err[1::2]
        z['error_'+name]=target
        z['ordinary_'+name]=C.paired(err)
        z['zero']=s.rms(action(truth)[::2]-action(truth)[1::2])
        idx,score=C.scores(y[i],r[i],cmd,'learn')
        for policy,choice in (('locked',C.apply(idx,score,lock)),('fixed',C.select(idx,score,10))):
            measurement=C.outcome(delta,choice)
            for key in ('change','bad','gain'):
                z[policy+'_'+key+'_'+name]=C.paired(measurement[key])
    co.save(f,**z)
    rec=dict(source=source,sha=co.sha(f),hold=int((hold>0).sum()),restart=int((restart>0).sum()),
        gap=float(abs(y[0]-base_y).max()))
    co.write(f.with_suffix('.json'),rec)
    print('HOLD',spec[-1],k,rec['hold'],rec['gap'],time.strftime('%T'),flush=True)
    return rec
def summarize():
    rows={}
    for k in (*S,*T):
        arrays=[]
        for j in tr.SEEDS:
            f=R/(tr.key(q.spec('abc',j))+'_'+k+'.npz')
            rec=read(f.with_suffix('.json'))
            assert rec['source']==[*sign(),co.sha(pred.signed(q.spec('abc',j)))]and rec['sha']==co.sha(f)
            with np.load(f)as a:arrays.append({name:a[name]for name in a.files})
        v={name:np.mean([a[name]for a in arrays],0)for name in arrays[0]}
        case=s.cases(other.alias(k))[-1][0]
        comp={'intact':v['error_intact']}
        if k in S:
            comp.update(gru=s.arr('gru',k,[case])[case],fixed=s.arr('fixed',k,[case])[case])
        else:comp.update(gru=other.col('p1s_gru',k,case),fixed=other.col('fixed',k,case))
        table={}
        for mode in MODES:
            obj=v['error_'+mode]
            table[mode]={name[:-len(mode)-1]:float(x.mean())for name,x in v.items()if name.endswith('_'+mode)}
            if mode!='intact':table[mode]['comparison']={name:s.diff(x-obj,378)for name,x in comp.items()}
        rows[k]=dict(metrics=table,baselines={name:float(x.mean())for name,x in comp.items()},zero=float(v['zero'].mean()),
               parents=len(comp['intact']),exposed=rec['hold'])
    assert len(rows)==18
    co.write(D/'reports'/'idle.json',dict(source=sign(),scope='post-hoc causal diagnostic, unchanged weights',groups=rows))
def main():
    co.verify();tr.setup()
    with (D/'state'/'idle.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in tr.SEEDS:
            spec=q.spec('abc',seed)
            m=tr.load(spec)
            for k in (*S,*T):run_one(m,spec,k)
        summarize()
if __name__=='__main__':main()
