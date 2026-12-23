"""P1P common observation/forecast API. Hidden labels have a separate path."""
import fcntl,json,time,sys,subprocess as sp
import numpy as np
import p1p_fit as fit
from p1p_data import co,D,read,ORDER,label
from p1k_data import controls,past,SCALES
def sign():return [co.sha(__file__),*fit.sig('base'),*fit.sig('bend'),co.sha(sys.modules[controls.__module__].__file__)]
def file(tag):return D/'pack'/(tag+'.npz')
def mark(tag):return [*sign(),tag,co.sha(label(tag)),*[co.sha(fit.path(k,tag))for k in ('base','bend')]]
def form(vis,plans,a,b):
    assert set(vis)=={'rx','valid','commands'}
    common=('physical','cost','theta','wide')
    baseline,c,_,_,_=controls(*[{k:z[k]for k in common}for z in (a,b)])
    select=c[:,8].astype(bool)
    replay=np.where(select[:,None,None],b['replay'],a['replay'])
    early_select=a['first_cost']>b['first_cost']
    y=np.where(early_select[:,None,None],b['early'],a['early'])
    obs=past(vis)
    unit=np.array([.002,.06,.05],dtype='f')
    def residual(value):
        return np.arcsinh(np.where(vis['valid']==1,vis['rx']-value,0)/unit)*.25
    hold=np.zeros_like(obs[:,:,:1]);hold[:,fit.K:]=1
    x=np.concatenate([obs,residual(replay),residual(y)*hold,hold],-1)
    q=np.concatenate([plans[...,None]/.08,baseline['best']/SCALES],-1)
    np.testing.assert_array_equal(q[:,1,:2],q[:,3,:2])
    return x,c,q
def load(tag,deep=False):
    f=file(tag);m=json.loads(f.with_suffix('.json').read_text())
    assert m['sha']==co.sha(f) and m['sig'][:-3]==[*sign(),tag]
    if deep:assert m['sig']==mark(tag)
    with np.load(f,allow_pickle=False)as z:return tuple(z[k]for k in ('x','context','plan','target','is_pair'))
def pack(tag):
    f=file(tag)
    if f.with_suffix('.json').exists():load(tag,True);return
    obs=read(tag,['rx','valid','commands','plans'])
    u=obs.pop('plans')
    a,b=[fit.load(k,tag)for k in ('base','bend')]
    x,c,q=form(obs,u,a,b)
    assert x.shape[1:]==(48,14) and c.shape[1:]==(12,)and q.shape[1:]==(4,10,7)
    # Data-generation metadata only sets the auxiliary loss mask.
    labels=read(tag,['truth','paired'])
    target=labels['truth']/SCALES
    assert all(v.dtype==np.float32 and np.isfinite(v).all() for v in (target,x,q,c))
    is_pair=labels['paired'].astype('f')
    assert np.all(is_pair.reshape(-1,4)==is_pair.reshape(-1,4)[:,:1])
    co.save(f,x=x,context=c,plan=q,target=target,is_pair=is_pair)
    co.write(f.with_suffix('.json'),dict(sig=mark(tag),sha=co.sha(f)))
    print('PACKED',tag,len(x),flush=True)
def main(follow=False):
    co.verify()
    with (D/'state'/'packing.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ORDER:
            for k in ('base','bend'):
                dest=fit.path(k,tag).with_suffix('.json')
                while follow and not dest.exists():
                    if sp.run(['tmux','has-session','-t','as-p1p'+k],capture_output=True).returncode and not dest.exists():
                        raise RuntimeError(k+' exited before '+tag)
                    time.sleep(2)
            pack(tag)
        co.write(D/'state'/'packed.json',dict(sig=sign(),files={k:co.sha(file(k))for k in ORDER}))
if __name__=='__main__':main('follow'in sys.argv)
