"""Inputs shared by all learned P1K--O runs. Forecast arrays contain NO measured future."""
import fcntl,json,time
import numpy as np
import p1o_physics as ph
import p1m as m
from p1m import D,co
TRAIN=tuple(f't{i:02}'for i in range(64))
SCALES=np.array([.08,3.,1.7,.08,1.5,1.7],dtype='f')
def sign():return [co.sha(__file__),*ph.signature('base'),*ph.signature('bend')]
def past(view):
    assert set(view)=={'commands','rx','valid'}
    y=view['rx'];valid=view['valid'];u=view['commands']
    assert y.shape==valid.shape==(*u.shape,3) and np.isin(valid,[0,1]).all()
    v=np.where(valid==1,y,0.)
    return np.concatenate([u[...,None]/.08,v/SCALES[:3],valid],-1).astype('f')
def controls(a,b):
    # Two model families, each with 5 plausible hypotheses and marginalized clock.
    w={k:np.concatenate([a[k],b[k]],1)for k in a}
    costs=w['cost']
    ids=np.argsort(costs,axis=1,kind='stable')
    row=np.arange(len(ids))
    a0=ids[:,0]
    mass=np.exp(-48*(costs-costs.min(1,keepdims=True)))
    mass/=mass.sum(1,keepdims=True)
    def gather(out,i):
        return out[row,i]
    def one(i):
        center=gather(w['physical'],i)
        ctx=np.column_stack([gather(w['theta'],i)*2-1,(i%5)*.5-1,i//5,
                             np.log1p(gather(costs,i)),np.log1p(costs.mean(1)),gather(mass,i)])
        return center,ctx.astype('f')
    y,c=one(a0)
    return dict(best=y,soft=(mass[:,:,None,None,None]*w['physical']).sum(1),
             wide=gather(w['wide'],a0),base=gather(a['physical'],a['cost'].argmin(1)),
             bend=gather(b['physical'],b['cost'].argmin(1))),c,one,ids,mass
def pack(tag):
    # Labels loaded separately and concatenated only for storage. No provenance flags in input.
    x=m.read(tag,['commands','rx','valid','plans'])
    u=x.pop('plans')
    view=past(x)
    a,b=[ph.load(k,tag)for k in ('base','bend')]
    w,ctx,_,_,_=controls(a,b)
    ref=np.concatenate([u[...,None]/.08,w['best']/SCALES],-1)
    return view,ctx,ref
def path(tag):return D/'data'/('pack_'+tag+'.npz')
def key(tag):
    return [*sign(),co.sha(m.path(tag)),*[co.sha(ph.file(k,tag))for k in ('base','bend')]]
def verify(tag,deep=False):
    f=path(tag)
    a=json.loads(f.with_suffix('.json').read_text())
    assert a['source']==(key(tag)if deep else [*sign(),*a['source'][-3:]]) and a['tag']==tag and a['sha']==co.sha(f)
    return a['sha']
def read(tag):
    verify(tag)
    with np.load(path(tag),allow_pickle=False)as q:
        return tuple(q[k]for k in ('past','context','plan','label'))
def main():
    co.verify()
    with (D/'state'/'pack.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ('valid',*m.TEST,*TRAIN):
            f=path(tag)
            if not f.with_suffix('.json').exists():
                view,ctx,plan=pack(tag)
                label=m.read(tag,['truth'])['truth'][...,:6]/SCALES
                assert all(np.isfinite(v).all()and v.dtype==np.float32 for v in (view,ctx,plan,label))
                assert view.shape[1:]==(48,7) and ctx.shape[1:]==(12,) and plan.shape[1:]==(4,10,7)
                np.testing.assert_array_equal(plan[:,1,:2],plan[:,3,:2])
                co.save(f,past=view,context=ctx,plan=plan,label=label)
                co.write(f.with_suffix('.json'),dict(tag=tag,sha=co.sha(f),source=key(tag)))
            print(tag,verify(tag,True)[:10],flush=True)
        co.write(D/'state'/'pack.json',dict(sig=sign(),files={tag:verify(tag)for tag in ('valid',*m.TEST,*TRAIN)}))
if __name__=='__main__':main()
