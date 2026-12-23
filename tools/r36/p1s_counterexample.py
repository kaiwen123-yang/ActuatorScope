"""Replay a pre-specified adverse pair after unblinding. Do not modify thresholds or the original data."""
import json,sys
import numpy as np
import p1s_data as d
import p1s_strict as x
from p1s_strict import data,R,C,co,tr
PARENT=1293
TAG='joint'
def mechanical():
    name,seed,n=data.ROOTS[TAG];a,b=2*PARENT,2*PARENT+2
    z,u,f,e,*_=d.sample(name,seed,n*2)
    z,u,f,e=(k[a:b]for k in (z,u,f,e))
    gold=data.read('scoring',TAG,data.sign())['y'][a:b]
    obj=data.read('observations',TAG,data.sign())
    np.testing.assert_array_equal(u.astype('f'),obj['u'][a:b])
    np.testing.assert_array_equal(f.astype('f'),obj['f'][a:b])
    steps={}
    for sub in (4,8,16):
        h,y=d.simulate(z,u,f,sub);y=y[:,2,:,:,:6]
        if sub==4:
            np.testing.assert_array_equal(y.astype('f'),gold)
            np.testing.assert_array_equal((np.rint((h[:,:,:3]+e)/d.p.UNIT)*d.p.UNIT).astype('f'),obj['rx'][a:b])
        out=C.signal(y)
        steps[str(sub)]=dict(changed=out[:,4].tolist(),wave=y[:,:,[*range(10)],4].tolist(),
           burden=(out[:,:,1:]>1e-7).any(-1).tolist(),gain=out[:,:,0].tolist())
    return dict(pair=PARENT,group=TAG,params=z.tolist(),commands=u[0,-5:].tolist(),plans=f[0,2].tolist(),
       measured_ending=obj['rx'][a:b,-5:].tolist(),substeps=steps)
def decision(spec):
    k=x.key(spec)
    y,r,u=x.predict(None,spec,TAG)
    lock=x.read(x.locked(spec))['thresholds']['8']
    scores=x.score(y,r,u);a=x.assign(scores,lock)['joint_1']
    selected=slice(PARENT*2,PARENT*2+2)
    out=dict(index=a[selected].tolist(),predicted=C.signal(y)[selected,4].tolist(),shaft=y[selected,:,:,4].tolist(),
          margin=x.spread_margin(y,u)[selected,4].tolist(),logit=r[selected,4,-2:].tolist()if r is not None else None,
          cutoff=lock['joint']['1']if r is not None else None,scores=scores['joint'][selected,4].tolist()if r is not None else None)
    return out
def main(which):
    co.verify();a=mechanical();a['systems']={}
    for m in which:
        for seed in tr.SEEDS:
            spec=x.q.spec(m,seed)
            assert x.read(x.report(spec))['source']==x.source(spec)
            a['systems'][x.key(spec)]=decision(spec)
    a['source']=[co.sha(__file__),*x.signature()]
    co.write(R/'results'/('counterexample_'+'_'.join(which)+'.json'),a)
    print('parent',PARENT,'theta',np.round(a['params'][0],6))
    for k,v in a['substeps'].items():print(k,'first',np.round(v['changed'][0],8),'peak',np.argmax(abs(np.asarray(v['wave'])[0,[0,4]]),1))
    print('decisions',{k:item['index']for k,item in a['systems'].items()})
if __name__=='__main__':main(sys.argv[1:]or ['abc','gru','detach'])
