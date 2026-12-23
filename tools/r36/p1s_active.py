"""Two decisions made in chronological order, with no access to the simulated label store.
Every first-stage ranking must have a receipt before the corresponding packet bank is opened.
"""
import os,json,sys,fcntl,time,subprocess as sp
import numpy as np,torch as t
from scipy.special import expit
import p1s_predict as pred
import p1s_acqworld as bank
from p1s_acqworld import A,K,WEIGHT,raw,ROOTS,H,N,R,p,co
from p1s_acqdata import T,G,TEST,SCHEDULE
from p1s_predict import tr,q,risk as C,read,D,SCALE
MODELS=('abc','gru','flat','detach','untyped')
ROUTES=('locked','q90')
def specs():
    return [s for s in q.jobs()if s[0]in MODELS and s[1]==1]
def sign():return [co.sha(__file__),*bank.sign(),*pred.sign()]
def version(spec,tag):
    return [co.sha(R/'surrogate'/(tag+'.npz')),co.sha(pred.signed(spec)),co.sha(pred.calibrator(spec)),*sign()]
def uid(spec,tag):return tr.key(spec)+'_'+tag
def receipt(role,spec,tag):return R/role/(uid(spec,tag)+'.json')
def deps(spec,tag):
    return [co.sha(R/'packet'/(tag+'.npz')),co.sha(receipt('decision',spec,tag)),*version(spec,tag)]
def policy_lock(spec):
    meta=read(pred.calibrator(spec))['locks']['8']
    a=meta['chosen']
    return dict(locked=a['threshold']if a is not None else np.inf,q90=meta['trials'][9]['threshold'])
def signal(y):
    rms=lambda v:np.sqrt(np.mean(v.astype(float)**2,-1))
    return np.stack((1000*rms(y[...,3]),abs(y[...,5]).max(-1),rms(y[...,5]),abs(y[...,4]).max(-1),rms(y[...,4])),-1)
def quantities(prefix,task):
    full=signal(np.concatenate([prefix,task],-2))
    last=signal(task)
    return np.concatenate([full[...,:1],last[...,:1],full[...,1:],last[...,1:]],-1)
def summarize(y,r,cmd,locks):
    # The common zero in menu slot 0 is the reference throughout.
    n=len(y)
    best,score=C.scores(y,r,cmd,'learn')
    choices={name:np.where(score>=locks[name],best,0).astype('i1')for name in ROUTES}
    g=r.astype(float)
    utility=8.*(g[...,0]-.5*g[...,5])-6.*expit(g[...,10])-2.*np.maximum(0.,(g[...,1:5]+g[...,6:10]).max(-1))
    utility[np.max(abs(cmd-cmd[:,:1]),axis=-1)<=1.e-7]=0.
    assert np.all(utility[:,0]==0)
    return choices,utility
def convert(x,m):
    return t.from_numpy(np.ascontiguousarray(x)).to(next(m.parameters()).device)
@t.inference_mode()
def init(m,x):
    c,u,o=(convert(x[k],m)for k in ('context','prior','event'))
    return m.scan(m.initial(c),u,o)[0]
@t.inference_mode()
def continuation(m,x,state,packets,skip):
    """Batch-independent computation for a single exposure duration. No pooling over options."""
    assert skip in (0,11,16)
    n,num,branches=packets.shape[:3]
    assert num==N and packets.shape[-2:]==(H,3)
    rows=np.repeat(np.arange(n),N*branches)
    slots=np.tile(np.repeat(np.arange(N),branches),n)
    q0=x['Q'][rows];cost=x['cost'][rows];mass=x['weight'][rows];j=x['j'][rows]
    plans=x['plans'][rows]
    u=x['pulses'][rows,slots];h=x['worlds'][rows,slots];S=x['derivative'][rows,slots]
    measured=packets.reshape(-1,H,3)
    s=tuple(z.repeat_interleave(N*branches,0)for z in state)
    if skip:
        # No evidence update or observation token for missing packets.
        prior=A.collapse(u[:,:skip],h[:,:skip],mass[:,None],j)
        s=m.scan(s,convert(prior,m))[0]
    if skip<H:
        prior,event,posterior,_,_=A.assemble(u[:,skip:],measured[:,skip:],h[:,skip:],j,S[:,skip:],cost,q0)
        s=m.scan(s,convert(prior,m),convert(event,m))[0]
        mass=posterior[:,-1]
    future=A.collapse(plans,x['planned'][rows,slots],mass[:,None,None],j)
    y,r=m.forecast(s,convert(future,m))
    y=y.cpu().numpy()*SCALE
    r=r.cpu().numpy()
    assert np.isfinite(y).all()and np.isfinite(r).all()
    return y,r,plans
def hypothesize(v):
    return (np.rint(v[...,:3]/p.UNIT)*p.UNIT).astype('f')
def value(sensors,utility):
    # The posterior over hidden explanations for a possible response can change the preferred action.
    norm=sensors.astype(float)/A.CHANNEL
    diff=norm[:,:,:,None]-norm[:,:,None,:]
    gap=np.log1p(.25*diff**2).mean((-1,-2))
    sim=WEIGHT*np.exp(-6.*gap)
    likelihood=sim/sim.sum(-1,keepdims=True)
    # A row-normalized observation model P(response | world); normalize marginal after mixing.
    joint=likelihood*WEIGHT[None,None,:,None]
    conditional=(joint.swapaxes(-2,-1)@utility).max(-1).sum(-1)
    common=(WEIGHT@utility).max(-1)
    info=conditional-common
    assert np.all(info>=-1.e-6)
    separable=(WEIGHT@gap)@WEIGHT
    return np.maximum(info,0.),separable
def reduce_front(simulated,ys,r,plans,locks):
    n=len(simulated)
    choices,utility=summarize(ys,r,plans,locks)
    u=utility.reshape(n,N,K,8)
    info,sep=value(hypothesize(simulated),u)
    out=dict(info=info,separability=sep,info_choice=info.argmax(1),sensor_choice=sep.argmax(1))
    for name,acts in choices.items():
        outcome=ys[np.arange(len(ys)),acts].reshape(n,N,K,10,6)
        costs=quantities(simulated,outcome)
        mean=WEIGHT@costs
        burden=(mean[:,:,2:]-mean[:,:1,2:])/np.tile(C.UNIT[1:],2)
        loss=mean[:,:,0]-mean[:,:1,0]+8.*np.maximum(0.,burden.max(-1))
        out[name+'_predicted']=mean
        out[name+'_net']=(-loss).argmax(1)
        out[name+'_cost']=loss
        out[name+'_joint']=(info-loss).argmax(1)
        out[name+'_anticipated_choice']=acts.reshape(n,N,K)
    return out
def blocks(x,n=16):
    for start in range(0,len(x['context']),n):
        yield start,{k:v[start:start+n]for k,v in x.items()}
def combine(rows):
    return {k:np.concatenate([v[k]for v in rows]) for k in rows[0]}
@t.inference_mode()
def before(m,feature,locks):
    assert set(feature)=={'context','prior','event','cost','weight','Q','worlds','derivative',
                          'planned','imagined','j','pulses','plans'}
    results=[]
    for _,x in blocks(feature):
        y,r,plans=continuation(m,x,init(m,x),hypothesize(x['imagined']),0)
        results.append(reduce_front(x['imagined'],y,r,plans,locks))
    return combine(results)
@t.inference_mode()
def after(m,feature,packets,locks,verify=False):
    results=[]
    for start,x in blocks(feature):
        n=len(x['context']);pack=packets[start:start+n]
        assert pack.shape==(n,N,G,H,3)
        s=init(m,x);out={}
        for label,skip in [('read',0),('masked',11),('blind',16)]:
            # All siblings share exactly the same model input if the entire prefix is masked.
            data=pack if skip<16 else pack[:,:,:1]
            y,r,plans=continuation(m,x,s,data,skip)
            decisions,_=summarize(y,r,plans,locks)
            for name,chosen in decisions.items():
                a=chosen.reshape(n,N,-1)
                out[name+'_'+label]=a if skip<16 else np.repeat(a,G,axis=2)
            if label!='blind':out[label+'_angles']=y[...,3].reshape(n,N,G,8,10)
            if start==0 and verify:
                check=pack.copy()
                if skip==0:
                    check[:,1:,1:]+=1
                    ids=(slice(None),0,slice(None))
                else:
                    check[:,:,:,:skip]+=1
                    ids=(slice(None),)*3
                alt,b,cmd=continuation(m,x,s,check,skip)
                pairs=[(y,alt),(r,b)]
                for orig,new in pairs:
                    a=orig.reshape(n,N,-1,*orig.shape[1:])
                    if skip==16:a=np.repeat(a,G,axis=2)
                    np.testing.assert_allclose(a[ids],new.reshape(a.shape)[ids],atol=2e-5,rtol=3e-5)
                if skip==16:
                    z,_=summarize(alt,b,cmd,locks)
                    for name,v in z.items():np.testing.assert_array_equal(v.reshape(n,N,G),out[name+'_'+label])
        results.append(out)
    return combine(results)
def one(spec):
    pred.cert(spec);locks=policy_lock(spec);m=tr.load(spec)
    for tag in ROOTS:
        # Causal fence. The first choice uses only common history plus model-generated packets.
        feature=bank.get(tag)
        if not receipt('decision',spec,tag).exists():
            action=before(m,feature,locks)
            raw.save('decision',uid(spec,tag),version(spec,tag),**action)
        chosen=raw.load('decision',uid(spec,tag),version(spec,tag))
        assert chosen['locked_joint'].shape==(len(feature['context']),)
        if not receipt('post',spec,tag).exists():
            measured=raw.load('packet',tag,raw.source())['measured']
            response=after(m,feature,measured,locks,verify=tag=='demo')
            raw.save('post',uid(spec,tag),deps(spec,tag),**response)
        raw.load('post',uid(spec,tag),deps(spec,tag),['locked_read'])
        print('TWO STEP',uid(spec,tag),time.strftime('%T'),flush=True)
    co.write(R/'state'/(tr.key(spec)+'.json'),dict(source=sign(),model=pred.cert(spec)['weight'],
        verified={k:[co.sha(receipt(role,spec,k))for role in ('decision','post')]for k in ROOTS}))
def test():
    # This is an interface test only. It does not load any non-pilot measurements or outcomes.
    for mode in ('abc','gru'):
        spec=q.spec(mode)
        m=tr.net.model(mode,1).cuda()
        checkpoint=tr.path(spec)
        if not checkpoint.exists():checkpoint=D/'resume'/checkpoint.name
        w=t.load(checkpoint,map_location='cpu',weights_only=True)
        m.load_state_dict(w['weights']);m.eval()
        x=bank.get('demo')
        locks=dict(locked=1.0,q90=0.)
        f=before(m,x,locks)
        packet=raw.load('packet','demo',raw.source())['measured']
        a=after(m,x,packet,locks,verify=True)
        sensors=np.zeros((len(packet),N,K,H,3))
        val,sep=value(sensors,np.random.default_rng(12).normal(size=(len(packet),N,K,8)))
        assert np.max(val)<1e-12 and not np.any(sep)
        assert all(np.isfinite(v).all()for v in [*f.values(),*a.values()])
        print('PILOT',mode,'epochs',len(w['curve']),'shape',f['info'].shape,a['locked_read'].shape,
            'null',float(val.max()),'MiB',t.cuda.max_memory_allocated()//2**20,flush=True)
def main(follow):
    co.verify();tr.setup()
    if 'test'in sys.argv:return test()
    with (R/'state'/'active.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left=specs()
        assert len(left)==len(MODELS)*3
        while left:
            ready=[s for s in left if pred.signed(s).exists()]
            if not ready:
                if not follow or (sp.run(['tmux','has-session','-t','as-p1sforecast'],capture_output=True).returncode and not all(pred.signed(s).exists()for s in left)):
                    raise RuntimeError(left)
                time.sleep(8);continue
            for s in ready:
                one(s);left.remove(s);t.cuda.empty_cache()
        co.write(R/'state'/'acted.json',dict(source=sign(),files={tr.key(s):co.sha(R/'state'/(tr.key(s)+'.json'))for s in specs()}))
if __name__=='__main__':main('follow'in sys.argv)
