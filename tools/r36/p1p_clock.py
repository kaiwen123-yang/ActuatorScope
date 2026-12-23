"""Secondary P1P conditional ambiguity diagnostic. Never read by training or selection."""
import json,sys,fcntl
import numpy as np
import p1p_score as s
from p1p_score import co,D,d,q
TAGS=('mix1','mix2','far','idle1','idle2','exact','coupled')
def stamp():return [co.sha(__file__),*s.signature()]
def folder(tag):return D/'tmp'/('clock_'+tag+'.npz')
def build(tag):
    z,x,u,*_=d.simulate(tag)
    assert np.all(z[:,16]>48)
    h0,y0=d.m.simulate(z,x,u)
    np.testing.assert_array_equal(y0[...,:6].astype('f'),d.read(tag,['truth'])['truth'])
    a,b,c,e=(1,14,0,5)if tag in ('exact','coupled')else(12,18,3,6)
    rx=np.arange(7)[None]
    tx=z[:,6:8].sum(1)[:,None]-rx
    ok=(tx>=a)&(tx<=b)&(rx>=c)&(rx<=e)
    w=ok*np.where((tx==a)|(tx==b),.5,1.)*np.where((rx==c)|(rx==e),.5,1.)
    w/=w.sum(1,keepdims=True)
    assert np.all(w[np.arange(len(z)),z[:,7].astype(int)]>0)
    values=[]
    for j in range(7):
        par=z.copy();mask=ok[:,j]
        par[mask,6]=tx[mask,j];par[mask,7]=j
        h,y=d.m.simulate(par,x,u)
        np.testing.assert_array_equal(h[...,:3],h0[...,:3])
        np.testing.assert_array_equal(y[...,:3],y0[...,:3])
        values.append(s.movement(y))
    if tag in s.PAIRS:
        assert (w.reshape(-1,4,7)==w[::4,None]).all()
        w=w[::4]
        val=s.interaction(np.stack(values))['long']
    else:val=np.stack(values)
    val=val.reshape(7,len(w),30).transpose(1,0,2)
    right=w.cumsum(1);left=right-w
    coupling=np.maximum(0,np.minimum(right[:,:,None],1-left[:,None,:])-np.maximum(left[:,:,None],1-right[:,None,:]))
    for ax in (1,2):np.testing.assert_allclose(coupling.sum(ax),w,atol=1.e-10)
    tri=.5*(coupling*np.sqrt(((val[:,:,None]-val[:,None])**2).mean(-1))).sum((1,2))
    center=(val*w[:,:,None]).sum(1)
    variance=((val-center[:,None])**2*w[:,:,None]).sum(1).mean(1)
    co.save(folder(tag),code=np.asarray(stamp()),val=val,w=w,tri=tri,variance=variance)
    print('Bound',tag,tri.mean(),variance.mean(),flush=True)
def assess(tag):
    with np.load(folder(tag))as a:
        np.testing.assert_array_equal(a['code'],stamp())
        w=a['w'];val=a['val'];variance=a['variance'];tri=a['tri']
    center=(val*w[:,:,None]).sum(1)
    def metric(pred):
        v=s.movement(pred)
        if tag in s.PAIRS:v=s.interaction(v[None])['long'][0]
        v=v.reshape(len(w),30)
        mse=((val-v[:,None])**2).mean(-1)
        loss=(mse*w).sum(1);expected=(np.sqrt(mse)*w).sum(1)
        np.testing.assert_allclose(loss,variance+((center-v)**2).mean(1))
        assert np.all(expected+1.e-8>=tri)
        return expected.mean(),loss.mean()
    results={}
    for k in ('best','port','gru','attention'):
        scores=[]
        if k=='best':scores=[metric(s.physics(tag)[0]['best'])]
        else:
            for seed in s.tr.SEEDS:
                with np.load(s.archive(q.job(k,seed=seed)))as r:scores.append(metric(r[tag]))
        rms,mse=np.mean(scores,0).tolist()
        results[k]=dict(mean_rms=rms,mse=mse,clock_fraction=float(variance.mean()/mse))
    return dict(n=len(w),profiles=int((w>0).sum()),lower=float(tri.mean()),var=float(variance.mean()),results=results)
def main():
    co.verify()
    if sys.argv[1]=='prepare':
        for tag in TAGS:build(tag)
        co.write(D/'state'/'clockdata.json',dict(code=stamp(),files={k:co.sha(folder(k))for k in TAGS}))
    else:
        rec=s.read(D/'state'/'clockdata.json')
        assert rec['code']==stamp()and all(co.sha(folder(k))==rec['files'][k]for k in TAGS)
        out={tag:assess(tag)for tag in TAGS}
        co.write(D/'reports'/'clock.json',dict(code=stamp(),source=rec,scope='privileged diagnostic; long effect for idle, action effect otherwise',stats=out))
        print('Clock checked',len(out),flush=True)
if __name__=='__main__':main()
