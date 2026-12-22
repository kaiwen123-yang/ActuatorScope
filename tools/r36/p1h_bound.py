"""Non-deployable information lower bounds. No latent time variable is input to a learned model."""
import json,numpy as np,time
from pathlib import Path
import p1h_bank as h
from p1h_bank import p,H

def analyze(tag):
    driver=h.get(tag)
    param=driver['params'];n=len(param)
    lo,hi,lb,ub=(12,18,3,6)if tag.startswith('ood')else (1,14,0,5)
    rx=np.arange(7)[None]
    cmd=param[:,6:8].sum(1)[:,None]-rx
    ok=(cmd>=lo)&(cmd<=hi)&(rx>=lb)&(rx<=ub)
    w=ok.astype(float)*np.where((cmd==lo)|(cmd==hi),.5,1.)*np.where((rx==lb)|(rx==ub),.5,1.)
    w/=w.sum(1,keepdims=True)
    assert (w[np.arange(n),param[:,7].astype(int)]>0).all()
    z=param[:,None].repeat(7,axis=1)
    z[:,:,6]=np.where(ok,cmd,param[:,6:7])
    z[:,:,7]=np.where(ok,rx,param[:,7:8])
    t0=time.monotonic()
    h0,y=p.simulate(z,driver['commands'],driver['plans'],sub=4)
    assert np.all(h0[...,:3]==h0[:,:1,:,:3]) and np.all(y[...,:3]==y[:,:1,:,:,:3])
    np.testing.assert_array_equal(y[np.arange(n),param[:,7].astype(int),...,:6],driver['truth'])
    q=y[:,:,:,:,3];actions=1000*(q[:,:,1:]-q[:,:,:1]).reshape(n,7,30)
    center=(actions*w[:,:,None]).sum(1)
    # Couple each delay with the reflected quantile. Both marginals are exactly w.
    right=np.cumsum(w,1);left=right-w
    pair=np.maximum(0,np.minimum(right[:,:,None],1-left[:,None,:])-np.maximum(left[:,:,None],1-right[:,None,:]))
    np.testing.assert_allclose(pair.sum(1),w,atol=1.e-12)
    np.testing.assert_allclose(pair.sum(2),w,atol=1.e-12)
    dist=np.sqrt(np.mean((actions[:,:,None]-actions[:,None])**2,axis=-1))
    lower=.5*(dist*pair).sum((1,2))
    loss=np.sqrt(np.mean((actions-center[:,None])**2,axis=-1))
    mean_loss=(w*loss).sum(1)
    assert (lower<=mean_loss+1.e-9).all()
    # Known family prior and all other true mechanisms are oracle privileges.
    nominal=(w[...,None]*actions).sum(1)
    np.testing.assert_allclose(nominal,center)
    p.co.save(H/'reports'/('clock_'+tag+'.npz'),center=center,weights=w,lower=lower,mean_loss=mean_loss,
              actions=actions,source=np.array([p.co.sha(__file__),p.co.sha(h.datafile(tag))]))
    print(tag,'seconds',round(time.monotonic()-t0,1),'LB',lower.mean(),'oracle mean',mean_loss.mean(),flush=True)
    return dict(n=n,clock_profiles=int(ok.sum()),exactly_one=int((ok.sum(1)==1).sum()),
                lower=float(lower.mean()),mean_estimator=float(mean_loss.mean()),
                minimum_pooled=float(np.sqrt((w*loss**2).sum(1).mean())),source=p.co.sha(h.datafile(tag)))
if __name__=='__main__':
    p.co.verify()
    stats={k:analyze(k)for k in h.TEST}
    p.co.write(H/'reports'/'clock.json',dict(scope='synthetic oracle, diagnostics only',hardware=False,sealed=False,
         code=[*h.src(),p.co.sha(__file__)],results=stats))
