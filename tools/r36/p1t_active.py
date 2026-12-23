"""Precommit the probe using imagined reports. After it is locked, enumerate actual packets for paired scoring."""
import os,sys,time,fcntl,subprocess as sp
import torch as t,numpy as np
import p1s_active as phases
import p1t_predict as pred
import p1t_active_world as world
from p1t_active_world import ROOTS,co,D,data,R,H,G,K,P,feat,SCALE,blocks,packed
from p1t_predict import q,tr,strict,C,read
from p1t_active_data import WEIGHTS
ROUTES=('strict','original')
MODES=('joint','gru','equal','nochart','noc','nopeak')
def specs():return [s for s in q.jobs()if s[0]in MODES]
def sign():return [co.sha(__file__),co.sha(phases.__file__),*world.sign(),*pred.sign()]
def identity(s,tag):return tr.key(s)+'_'+tag
def marker(s):return R/'state'/(tr.key(s)+'.json')
def before_sign(s,tag):
    return [co.sha(pred.receipt(s)),co.sha(pred.locked(s)),co.sha(R/'state'/(tag+'_assumed.json')),*sign()]
def post_sign(s,tag):
    return [co.sha(data.path('decisions',identity(s,tag))),*[co.sha(R/'state'/(tag+'_'+k+'.json'))for k in ('read','skipped','blind')],*before_sign(s,tag)]
def choices(y,r,u,locks):
    idx,quality=C.scores(y,r,u,'learn')
    original=C.apply(idx,quality,locks['original'])
    v=strict.score(y,r[...,:12],u)['joint']
    strict_action=np.where(v.max(-1)>locks['strict']['joint']['1'],v.argmax(-1),0)
    return {'original':original,'strict':strict_action}
def ranking(x,y,acts):
    n=len(x['context']);sensors=world.synth(x).astype(float)/feat.SENSOR
    dist=sensors[:,:,:,None]-sensors[:,:,None,:]
    separate=1.-np.exp(-6.*np.log1p(.25*dist**2).mean((-1,-2)))
    z=WEIGHTS[:,None]*WEIGHTS[None]
    info=(separate*z).sum((-1,-2))
    result=dict(separation=info,signal=info.argmax(1))
    unit=np.tile(C.UNIT[1:],2)
    for method,chosen in acts.items():
        a=chosen.reshape(n,P,K)
        mixed=(a[:,:,:,None]!=a[:,:,None,:])
        useful=(separate*z*mixed).sum((-1,-2))
        terminal=y[np.arange(len(chosen)),chosen].reshape(n,P,K,10,6)
        metrics=phases.quantities(x['imagined'],terminal)
        expected=WEIGHTS@metrics
        extra=(expected[:,:,2:]-expected[:,:1,2:])/unit
        cost=expected[:,:,0]-expected[:,:1,0]+8.*np.maximum(0.,extra.max(-1))
        allow=useful>=.02;allow[:,0]=True
        result[method+'_probe']=np.where(allow,cost,np.inf).argmin(1)
        result[method+'_unrestricted']=cost.argmin(-1)
        result[method+'_preference']=useful
        result[method+'_anticipated']=a
        result[method+'_cost']=cost
    return result
def to(x,m):
    return t.from_numpy(np.ascontiguousarray(x)).to(next(m.parameters()).device)
@t.inference_mode()
def start(m,visible):
    c=to(visible['context'],m)
    u,o,v,z=(to(visible[k],m)for k in ('coast','received','supports','taps'))
    return m.scan(m.initial(c),u,o,v,z)[0]
@t.inference_mode()
def move(m,initial,x,skip):
    assert set(x)=={'coast','received','supports','taps','branch'}
    n,options,num=x['coast'].shape[:3]
    assert options==P and skip in (0,1,2)
    reps=options*num
    expand=lambda z:z.reshape(n*reps,*z.shape[3:])
    state=tuple(r.repeat_interleave(reps,dim=0)for r in initial)
    results=[]
    for begin in range(0,n*reps,1024):
        sel=slice(begin,begin+1024)
        h=tuple(v[sel]for v in state)
        u,p,a,w,branch=(to(expand(x[k])[sel],m)for k in ('coast','received','supports','taps','branch'))
        if skip:h=m.autonomous(h,u[:,:skip*8])[0]
        if skip<2:h=m.scan(h,u[:,skip*8:],p[:,skip*8:],a[:,skip:],w[:,skip:])[0]
        y,r=m.forecast(h,branch)
        results.append((y.cpu().numpy()*SCALE,r.cpu().numpy()))
    y,r=[np.concatenate(items)for items in zip(*results)]
    assert np.isfinite(y).all()and np.isfinite(r).all()
    return y,r
def unpack(visible,k):
    return {name:v[k:k+world.BLOCK]for name,v in visible.items()}
def commands(x,n):
    return np.repeat(x['plans'],P*n,axis=0)
def before(m,tag,locks):
    visible=world.common(tag)
    rows=[]
    for i in blocks(tag):
        x=unpack(visible,i)
        z=packed(tag,i,'assumed')
        y,r=move(m,start(m,x),z,0)
        selected=choices(y,r,commands(x,K),locks)
        rows.append(ranking(x,y,selected))
    return phases.combine(rows)
def after(m,tag,locks):
    visible=world.common(tag);outputs=[]
    for i in blocks(tag):
        x=unpack(visible,i);hist=start(m,x);n=len(x['context'])
        out={}
        for role in ('read','skipped','blind'):
            count,skip=world.METHODS[role]
            forms=packed(tag,i,role)
            y,r=move(m,hist,forms,skip)
            act=choices(y,r,commands(x,count),locks)
            for name,a in act.items():
                out[name+'_'+role]=np.broadcast_to(a.reshape(n,P,count),(n,P,G)).astype('i1')
            if role!='blind':out[role+'_angles']=y[...,3].reshape(n,P,G,8,10)
            if tag=='pilot':
                alt={k:v.copy()for k,v in forms.items()}
                if skip:
                    alt['received'][:,:,:,:8*skip]+=1
                    alt['supports'][:,:,:,:skip]+=.8
                    alt['taps'][:,:,:,:skip]-=.3
                else:
                    alt['received'][:,1:]+=1.
                v,b=move(m,hist,alt,skip)
                index=np.ones((n,P,count),bool)
                if not skip:index[:,1:]=False
                test=index.reshape(-1)
                for first,second in ((y,v),(r,b)):
                    np.testing.assert_allclose(first[test],second[test],atol=.0002,rtol=1e-5)
        outputs.append(out)
    return phases.combine(outputs)
def one(s):
    pred.certify(s);m=tr.load(s)
    locks=read(pred.locked(s))['gates']['8']
    for tag in ROOTS:
        key=identity(s,tag)
        if not data.path('decisions',key).with_suffix('.json').exists():
            first=before(m,tag,locks)
            data.store('decisions',key,before_sign(s,tag),**first)
        chosen=data.get('decisions',key,before_sign(s,tag))
        assert chosen['strict_probe'].shape==(ROOTS[tag][1],)
        if not data.path('actions',key).with_suffix('.json').exists():
            post=after(m,tag,locks)
            data.store('actions',key,post_sign(s,tag),**post)
        actions=data.get('actions',key,post_sign(s,tag),['strict_blind'])
        assert not np.diff(actions['strict_blind'],axis=-1).any()
        print('SELECTED',key,time.strftime('%T'),flush=True)
    co.write(marker(s),dict(code=sign(),weight=pred.certify(s)['weight'],
       files={k:[co.sha(data.path(where,identity(s,k)))for where in ('decisions','actions')]for k in ROOTS}))
def pilot():
    spec=q.spec('joint')
    # A partial checkpoint exercises the contract only. No generated output is scored.
    f=D/'resume'/tr.path(spec).name
    if not f.exists():f=tr.path(spec)
    for mode in ('joint','gru'):
        m=tr.net.model(mode).cuda().eval()
        if mode=='joint':m.load_state_dict(t.load(f,map_location='cpu',weights_only=True)['weights'])
        gate=dict(original={'chosen':{'threshold':.5}},strict={'joint':{'1':1.}})
        first=before(m,'pilot',gate)
        final=after(m,'pilot',gate)
        assert first['strict_probe'].shape==(64,)and final['original_read'].shape==(64,9,6)
        print('CONTRACT',mode,len(first),len(final),time.strftime('%T'),flush=True)
def main(follow):
    co.verify();tr.setup()
    if 'pilot'in sys.argv:return pilot()
    with (R/'state'/'infer.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        remaining=specs()
        while remaining:
            ready=[s for s in remaining if pred.receipt(s).exists()]
            if not ready:
                if not follow or (sp.run(['tmux','has-session','-t','=as-p1tforecast'],capture_output=True).returncode and not all(pred.receipt(s).exists()for s in remaining)):raise RuntimeError(remaining)
                time.sleep(15);continue
            for s in ready:
                one(s);remaining.remove(s);t.cuda.empty_cache()
        co.write(R/'state'/'actions.json',dict(code=sign(),models={tr.key(s):co.sha(marker(s))for s in specs()}))
if __name__=='__main__':main('follow'in sys.argv)
