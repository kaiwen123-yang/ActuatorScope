"""Independent P1R follow-up. One causal change to A, retrained end to end with the same B/C."""
import sys,fcntl,json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch as t
import p1r_score as s
from p1r_score import co,d,A,q,tr,C,TEST,D,read
from p1r_world import fit
E=D/'support'
for name in ('state','raw','base','bend','world','pack','models','pred','resume','logs','reports'):
    (E/name).mkdir(exist_ok=True,parents=True)
SEEDS={tag:398300+i for i,tag in enumerate(TEST)}
def sign():return [co.sha(__file__),*A.signature()]
def attach():
    # This standalone process writes only fresh synthetic parents and their matching calibrations.
    assert E.resolve().parent==D.resolve()and E.name=='support'
    assert not (set(SEEDS.values())&{v[0]for v in d.TAGS.values()})
    d.D=fit.D=A.world.D=E
    d.ORDER=TEST
    for tag in TEST:d.TAGS[tag]=(SEEDS[tag],1024)
def support(cost):
    # Prior of .95 on the calibrated device. Two consecutive log odds tests,
    # time t uses only costs after actual arrival through t.
    raw=A.posterior(cost)
    odds=1.6*(cost[:,:,0]-cost[:,:,1:].min(-1))-np.log(7.*19.)
    prev=np.column_stack([np.full(len(odds),-1.),odds[:,:-1]])
    gain=1.-np.exp(-np.maximum(0.,np.minimum(odds,prev)))
    weights=(raw*gain[:,:,None]).astype('f')
    weights[:,:,0]+=1.-gain
    np.testing.assert_allclose(weights.sum(-1),1.,atol=1e-6)
    assert np.all(weights[:,0,0]==1.)
    return weights
def make_flow(u,rx,h,mass,b,plans):
    x=A.features(u,h,mass[:,:-1],b['j'])
    observed=(mass[:,1:,:,None]*h).sum(-2)/d.SCALE
    after=np.concatenate([rx/d.SCALE[:3],observed,np.ones_like(rx[:,:,:1])],-1).astype('f')
    f=A.features(plans,b['plan'].transpose(0,2,3,4,1,5),mass[:,A.OFFSETS,None,None],b['j'])
    return x,after,f
def path(tag):return E/'pack'/(tag+'.npz')
def pack(tag):
    obs,b,u,rx,h,cost=A.view(tag)
    weights=support(cost)
    x,o,f=make_flow(u,rx,h,weights,b,obs['plans'])
    if tag in ('valid','up','rest60'):
        after_rx=rx.copy();after_rx[:,37:]*=-1
        changed=support(A.evidence(after_rx,h))
        np.testing.assert_array_equal(changed[:,:38],weights[:,:38])
    extra={}
    if tag in TEST:
        for ending,flag in [('normal',True),('fixed',False)]:
            a1,a2,p0,p1=A.assemble(tag,flag)
            np.testing.assert_array_equal(a1,b['context'])
            extra['x_'+ending]=a2;extra['o_'+ending]=p0
            extra['f_'+ending]=p1
    y=d.load(tag,['truth','history'])
    np.testing.assert_array_equal(f[:,:,1,:2],f[:,:,3,:2])
    target=path(tag)
    co.save(target,context=b['context'],x=x,o=o,f=f,target=y['truth']/d.SCALE,one=y['history'][:,48:]/d.SCALE,**extra)
    co.write(target.with_suffix('.json'),dict(source=sign(),tag=tag,sha=co.sha(target),raw=co.sha(d.path(tag)),
           mass_active=(weights[:,A.OFFSETS,0]<.95).mean(0).tolist()))
    print('PACK',tag,flush=True)
def get(tag,names=('context','x','o','f','target','one')):
    f=path(tag)
    meta=read(f.with_suffix('.json'))
    assert meta['source']==sign() and meta['sha']==co.sha(f)and meta['tag']==tag
    with np.load(f)as box:return tuple(box[k]for k in names)
def prepare(roots):
    if roots:
        attach()
        tags=TEST
    else:tags=(*d.TRAIN,'valid')
    with ProcessPoolExecutor(6)as pool:list(pool.map(pack,tags))
    co.write(E/'state'/('test.json'if roots else 'train.json'),dict(source=sign(),tags={tag:co.sha(path(tag))for tag in tags}))
if __name__=='__main__':
    co.verify();mode=sys.argv[1]
    if mode=='train':prepare(False)
    elif mode=='test':prepare(True)
    else:
        attach()
        if mode=='generate':
            for tag in TEST:d.make(tag)
        elif mode=='world':A.world.main()
        elif mode in ('base','bend'):fit.run(mode)
        else:raise KeyError(mode)
