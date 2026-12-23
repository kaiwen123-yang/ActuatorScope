"""Post-hoc test: retire only evidence accumulated since the previous loading episode.
The time of a load change and all teacher states are unavailable to the observer.
"""
import os,sys,time,fcntl,hashlib,json
import numpy as np,torch as t
import p1s_idle as old
from p1s_idle import s,other,q,co,C,tr,D,pred,SCALE,read
S=(*s.REST,'normal','joint')
T=('idle_j','idle_f','idle_k','idle_all','rest99')
MODES=('intact','previous','suspend','load','protect_j','retain_shared','selective')
K=len(MODES)
W=D/'episode'
W.mkdir(exist_ok=True)
def signature():return [co.sha(__file__),*old.sign()]
@t.inference_mode()
def predict(m,b):
    c,x,o,f=b;n=len(c)
    tile=lambda a:a.repeat(K,*([1]*(a.ndim-1)))
    quiet,restart,begin=old.intervals(x)
    # Store the slow state just before the most recent new nonzero pressure plateau.
    # A seven-tick pulse is not assumed. Any nontrivial command change can open an episode.
    u=x[...,0]
    changed=(u!=0)&((u-t.nn.functional.pad(u[:,:-1],(1,0))).abs()>.0125)
    state=m.initial(tile(c));anchor=state[0];log_start=state[3]
    pre=tile(x);logged=tile(o);drive=m.drive(pre);embedded=m.signal(logged)
    norm=x.new_tensor(SCALE[:3]/tr.A.CHANNEL)
    fit=lambda z:t.log1p(.25*((o[:,:,:3]-z)*norm).square()).mean(-1)
    raw=fit(x[:,:,1:4]);new=fit(o[:,:,3:6])
    signal=(raw-new).clamp(min=0.,max=2.)
    record=t.zeros_like(u[:,0])
    # The dose is varied in a single direction; the commanded sequence always stays intact.
    decay=x.new_tensor([[0,0,0],[1,1,1],[1,1,1],[1,1,1],[0,1,1],[0,0,1],[1,1,1]])[:,None,:]
    for i in range(112):
        save=tile(changed[:,i:i+1])
        anchor=t.where(save,state[0],anchor);log_start=t.where(save,state[3],log_start)
        record=(record*.76+signal[:,i])*restart[:,i]
        trusted=1.-t.exp(-1.8*record)
        state,y,_=m.advance(state,pre[:,i],drive[:,i])
        row=logged[:,i].unflatten(0,(K,n)).clone()
        # Permit only evidence-consistent inertia changes on the selective path.
        go=t.ones_like(raw[:,i]);off=go*0.
        load=t.stack((go,go,off,go,go,go,trusted),0)
        labor=t.stack((go,go,off,off,off,go,(raw[:,i]-1.).clamp(0.,1.)*(1.-trusted)),0)
        gate=t.stack((load,labor,labor,labor,go.expand(K,n),go.expand(K,n)),-1)
        gate=t.where(restart[:,i][None,:,None],gate,1.)
        stop=quiet[:,i][None,:,None]&decay.bool()
        # A protected slow coordinate continues to receive messages, including under zero commands.
        gate[:,:,:4]=t.where(stop[:,:,[0,1,2,2]],0.,gate[:,:,:4])
        row[:,:,12:36:4]*=gate
        state=m.observe(state,pre[:,i],y,row.flatten(0,1),embedded[:,i])
        a,h,e,logit,initial=state
        rate=(.08*stop.float()).flatten(0,1)
        slow=a+(t.nn.functional.pad(rate,(0,1))[:,:,None]*(anchor-a).unflatten(-1,(4,-1))).flatten(1)
        logits=logit+rate*(log_start-logit)
        state=slow,h,e,logits,initial
    y,risk=m.forecast(state,tile(f[:,2]))
    return y.reshape(K,n,8,10,6).cpu().numpy()*SCALE,risk.reshape(K,n,8,12).cpu().numpy()
def metrics(future,risk,y,cmd,tag,lock):
    effect=lambda v:1000.*(v[:,1:4,:,3].astype(float)-v[:,:1,:,3])
    truth=effect(y);z=C.signal(y)
    out={}
    for i,key in enumerate(MODES):
        diff=effect(future[i])-truth
        err=s.rms(diff)
        primary=s.rms(diff[1::2]-diff[::2])if tag in (*s.REST,'rest99')else C.paired(err)if tag=='normal'else err[1::2]
        ix,score=C.scores(future[i],risk[i],cmd,'learn')
        a=C.apply(ix,score,lock)
        job=C.outcome(z,a)
        out[key]=np.column_stack((primary,C.paired(err),C.paired(job['gain']),C.paired(job['bad']),C.paired(job['change'])))
    return out
def path(seed,tag):return W/f'{seed}_{tag}.npz'
def one(m,seed,tag):
    spec=q.spec('abc',seed)
    v=path(seed,tag)
    code=[co.sha(pred.signed(spec)),*signature()]
    if v.with_suffix('.json').exists():
        z=read(v.with_suffix('.json'))
        assert z['code']==code and co.sha(v)==z['file'];return
    data=old.inputs(tag);outs=[]
    for i in range(0,len(data[0]),128):outs.append(predict(m,tuple(t.from_numpy(x[i:i+128]).cuda()for x in data)))
    y,r=(np.concatenate(item,axis=1)for item in zip(*outs))
    if tag in S:ref=pred.forecast(spec,tag)['y'][:,2]
    else:ref=other.p.forecast(('p1s_abc',24,seed),tag)['y'][:,2]
    gap=float(abs(y[0]-ref).max())
    assert gap<8e-5
    if tag in ('normal','joint'):
        for alt in y:np.testing.assert_allclose(y[0],alt,atol=8e-5,rtol=1e-5)
    raw=(s.d if tag in S else other.d).read(tag,['truth','plans'])
    values=metrics(y,r,raw['truth'][:,2],raw['plans'][:,2],tag,read(pred.calibrator(spec))['locks']['8'])
    co.save(v,**values)
    co.write(v.with_suffix('.json'),dict(code=code,file=co.sha(v),gap=gap))
    print('EPISODE',seed,tag,gap,time.strftime('%T'),flush=True)
def summary():
    result={}
    for tag in (*S,*T):
        rows=[]
        for seed in tr.SEEDS:
            with np.load(path(seed,tag))as a:rows.append(np.stack([a[k]for k in MODES]))
        array=np.mean(rows,0)
        out={}
        for i,name in enumerate(MODES):
            metrics={}
            for j,field in enumerate(('primary','average','gain','bad','change')):
                values=array[i,:,j]
                delta=(values-array[0,:,j])*(1 if field=='gain'else -1)
                metrics[field]=dict(mean=float(values.mean()),vs_intact=s.diff(delta,330))
            out[name]=metrics
        result[tag]=out
    co.write(D/'reports'/'episode.json',dict(source=signature(),rows=result,scope='diagnostic, 11 x 6 x 5 comparisons'))
def main():
    co.verify();tr.setup()
    with (D/'state'/'episode.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed in tr.SEEDS:
            m=tr.load(q.spec('abc',seed))
            for tag in (*S,*T):one(m,seed,tag)
        summary()
if __name__=='__main__':main()
