"""Conditional clock ambiguity under the new static-parameter teachers. Privileged diagnostic only."""
import json
import numpy as np
import p1o_score as o
from p1o_score import batch,tr,m,ph,controls,D,co
def effect(x):
    return (1000*(x[:,1:,:,3].astype(float)-x[:,:1,:,3])).reshape(len(x),30)
def analyze(tag):
    assert tag!='m6'
    z,x,u,*_=m.sample(tag)
    n=len(x)
    assert (z[:,16]>48).all()
    h0,y0=m.simulate(z,x,u)
    np.testing.assert_array_equal(y0.astype('f'),m.read(tag,['truth'])['truth'])
    lo,hi,a,b=(12,18,3,6) if tag in ('m5','m7','joint2')else (1,14,0,5)
    rx=np.arange(7)[None,:]
    tx=z[:,6:8].sum(1)[:,None]-rx
    ok=(tx>=lo)&(tx<=hi)&(rx>=a)&(rx<=b)
    w=ok*np.where((tx==lo)|(tx==hi),.5,1.)*np.where((rx==a)|(rx==b),.5,1.)
    w/=w.sum(1,keepdims=True)
    actions=[]
    for i in range(7):
        params=z.copy()
        mask=ok[:,i]
        params[mask,6]=tx[mask,i];params[mask,7]=i
        h,y=m.simulate(params,x,u)
        np.testing.assert_array_equal(h[...,:3],h0[...,:3])
        np.testing.assert_array_equal(y[...,:3],y0[...,:3])
        actions.append(effect(y))
    actions=np.stack(actions,1)
    center=(actions*w[:,:,None]).sum(1)
    var=((actions-center[:,None])**2*w[:,:,None]).sum(1).mean()
    right=w.cumsum(1);left=right-w
    pairs=np.maximum(0,np.minimum(right[:,:,None],1-left[:,None,:])-np.maximum(left[:,:,None],1-right[:,None,:]))
    for axis in (1,2):np.testing.assert_allclose(pairs.sum(axis),w,atol=1.e-10)
    lower=.5*((np.sqrt(np.mean((actions[:,:,None]-actions[:,None])**2,-1)))*pairs).sum((1,2))
    def estimate(y):
        f=effect(y)
        mse=((actions-f[:,None])**2).mean(2)
        error=float((np.sqrt(mse)*w).sum(1).mean())
        risk=float((mse*w).sum(1).mean())
        bias=float(((f-center)**2).mean())
        np.testing.assert_allclose(var+bias,risk)
        assert error>=lower.mean()-1.e-9
        return error,risk,bias
    control=controls(*[ph.load(k,tag)for k in ('base','bend')])[0]['best']
    rows={}
    for k in ('best','joint','gru','attention','cold'):
        items=[]
        if k=='best':items.append(estimate(control))
        else:
            for s in tr.SEEDS:
                spec=batch.job(k,s=s)
                batch.receipt(spec)
                with np.load(o.archive(spec))as pred:items.append(estimate(pred[tag]))
        rms,risk,bias=np.mean(items,0).tolist()
        rows[k]=dict(integrated_rms=rms,conditional_mse=risk,beyond_clock=bias,clock_fraction=float(var/risk))
    return dict(n=n,profiles=int(ok.sum()),triangle=float(lower.mean()),variance=float(var),methods=rows)
if __name__=='__main__':
    co.verify()
    assert (D/'state'/'scored.json').exists()
    table={}
    for tag in m.TEST:
        if tag=='m6':continue
        table[tag]=analyze(tag)
        print(tag,table[tag]['triangle'],table[tag]['methods']['joint'],flush=True)
    co.write(D/'reports'/'clock.json',dict(hardware=False,scope='oracle retrospective only, no switched loads',
             code=[co.sha(__file__),co.sha(m.__file__),co.sha(D/'state'/'scored.json')],table=table))
